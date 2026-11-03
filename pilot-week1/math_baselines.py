"""Independent, direct mathematical baselines for the week-one pilot.

These functions know the declared objective. They do not import the candidate
objectives or intervention contracts. This is a loss-and-gradient reference,
not an independently validated complete training implementation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F


def vae_reference_loss(outputs: Mapping[str, Tensor], x: Tensor, beta: Any) -> Tensor:
    """Batch mean of pixel-summed Bernoulli NLL plus beta times analytic KL.

    The first dimension of each tensor is the batch dimension. The Bernoulli
    term is evaluated through log probabilities instead of BCEWithLogits.
    """
    logits, mu, logvar = (outputs[key] for key in ("logits", "mu", "logvar"))
    if logits.shape != x.shape or logits.ndim < 2 or logits.shape[0] == 0:
        raise ValueError("logits and x must have the same nonempty batched shape")
    if mu.shape != logvar.shape or mu.ndim < 2 or mu.shape[0] != x.shape[0]:
        raise ValueError("mu and logvar must share a batched shape matching x")
    beta_tensor = torch.as_tensor(beta, dtype=logits.dtype, device=logits.device)
    if beta_tensor.numel() != 1:
        raise ValueError("the declared VAE objective requires scalar beta")
    beta_tensor = beta_tensor.reshape(())
    log_likelihood = x * F.logsigmoid(logits) + (1 - x) * F.logsigmoid(-logits)
    reconstruction_nll = -log_likelihood.flatten(start_dim=1).sum(dim=1)
    # KL[N(mu, exp(logvar)) || N(0, 1)], summed over latent dimensions.
    kl = 0.5 * (mu.square() + torch.exp(logvar) - 1 - logvar)
    kl_per_sample = kl.flatten(start_dim=1).sum(dim=1)
    return (reconstruction_nll + beta_tensor * kl_per_sample).mean()


def ddpm_reference_loss(
    prediction: Tensor, noise: Tensor, t: Tensor, weights: Any
) -> Tensor:
    """Weighted batch mean of per-sample epsilon-prediction MSE.

    ``weights`` must already contain the weight for each sample's timestep;
    this interface does not accept a full T-entry schedule to index using t.
    A scalar constant, [B], or [B, 1, ...] is accepted. No normalization by
    sum(weights) is performed: that would define a different objective.
    """
    if prediction.shape != noise.shape or prediction.ndim < 2:
        raise ValueError("prediction and noise must share a batched shape")
    batch_size = prediction.shape[0]
    if batch_size == 0:
        raise ValueError("an empty batch cannot define a mean objective")
    if not isinstance(t, Tensor) or t.ndim != 1 or t.shape[0] != batch_size:
        raise ValueError("t must have shape [B]; weights are already selected")
    sample_weights = torch.as_tensor(
        weights, dtype=prediction.dtype, device=prediction.device
    )
    if sample_weights.numel() == 1:
        sample_weights = sample_weights.reshape(()).expand(batch_size)
    elif (
        sample_weights.ndim >= 1
        and sample_weights.shape[0] == batch_size
        and sample_weights.numel() == batch_size
    ):
        sample_weights = sample_weights.reshape(batch_size)
    else:
        raise ValueError("weights must be scalar, [B], or [B, 1, ...]")
    squared_error = (prediction - noise).square()
    per_sample_mse = squared_error.flatten(start_dim=1).mean(dim=1)
    return (sample_weights * per_sample_mse).mean()


def _parameter_gradients(loss: Tensor, params: list[Tensor]) -> tuple[Tensor | None, ...]:
    if not loss.requires_grad:
        return tuple(None for _ in params)
    return torch.autograd.grad(
        loss, params, allow_unused=True, retain_graph=True, create_graph=False
    )


def compare_loss_and_gradients(
    candidate_loss: Tensor,
    reference_loss: Tensor,
    params: Iterable[Tensor],
    atol: float = 1e-9,
    rtol: float = 1e-7,
) -> dict[str, Any]:
    """Compare scalar values and gradients without writing to ``param.grad``.

    Frozen parameters are excluded. An unused parameter's gradient is zero,
    which correctly handles equivalent constant/unused terms. No active
    parameters, or no reference dependency on them, is inconclusive and must
    not produce a passing training-objective check. Graphs are retained so a
    caller may run another verifier on the same forward computation.
    """
    if not isinstance(candidate_loss, Tensor) or not isinstance(reference_loss, Tensor):
        raise TypeError("both losses must be torch tensors")
    if candidate_loss.numel() != 1 or reference_loss.numel() != 1:
        raise ValueError("both losses must be scalar-valued")
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be finite and nonnegative")
    all_params = list(params)
    if any(not isinstance(param, Tensor) for param in all_params):
        raise TypeError("params must contain only torch tensors")
    # Shared/tied parameters are one mathematical variable, not two tests.
    unique_params = list({id(param): param for param in all_params}.values())
    active = [param for param in unique_params if param.requires_grad]
    candidate_value = float(candidate_loss.detach().item())
    reference_value = float(reference_loss.detach().item())
    finite_losses = math.isfinite(candidate_value) and math.isfinite(reference_value)
    loss_residual = abs(candidate_value - reference_value)
    loss_tolerance = atol + rtol * abs(reference_value)
    loss_passed = finite_losses and loss_residual <= loss_tolerance
    result: dict[str, Any] = {
        "candidate_loss": candidate_value,
        "reference_loss": reference_value,
        "loss_residual": loss_residual,
        "loss_tolerance": loss_tolerance,
        "loss_passed": bool(loss_passed),
        "max_gradient_residual": None,
        "gradients_passed": False,
        "finite_losses": finite_losses,
        "finite_gradients": None,
        "num_parameters": len(unique_params),
        "num_active_parameters": len(active),
        "num_frozen_parameters": len(unique_params) - len(active),
        "candidate_unused_parameters": None,
        "reference_unused_parameters": None,
        "gradient_details": [],
        "passed": False,
        "status": "inconclusive",
        "reason": None,
    }
    if not active:
        result["reason"] = "no_active_parameters"
        return result

    candidate_grads = _parameter_gradients(candidate_loss.reshape(()), active)
    reference_grads = _parameter_gradients(reference_loss.reshape(()), active)
    result["candidate_unused_parameters"] = sum(g is None for g in candidate_grads)
    result["reference_unused_parameters"] = sum(g is None for g in reference_grads)
    reference_connected = any(g is not None for g in reference_grads)
    all_gradients_passed = True
    all_finite_gradients = True
    maximum_residual = 0.0
    details = []
    for index, (param, candidate_grad, reference_grad) in enumerate(
        zip(active, candidate_grads, reference_grads)
    ):
        candidate = torch.zeros_like(param) if candidate_grad is None else candidate_grad
        reference = torch.zeros_like(param) if reference_grad is None else reference_grad
        # Permit sparse gradients from embedding-like implementations.
        if candidate.is_sparse:
            candidate = candidate.to_dense()
        if reference.is_sparse:
            reference = reference.to_dense()
        finite = bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all())
        residual = (candidate - reference).abs()
        max_residual = float(residual.max().item()) if residual.numel() else 0.0
        close = finite and bool((residual <= atol + rtol * reference.abs()).all())
        all_gradients_passed = all_gradients_passed and close
        all_finite_gradients = all_finite_gradients and finite
        maximum_residual = max(maximum_residual, max_residual) if finite else math.inf
        details.append({
            "active_parameter_index": index,
            "shape": list(param.shape),
            "candidate_unused": candidate_grad is None,
            "reference_unused": reference_grad is None,
            "max_residual": max_residual,
            "finite": finite,
            "passed": close,
        })
    result.update({
        "max_gradient_residual": maximum_residual,
        "gradients_passed": bool(all_gradients_passed and reference_connected),
        "finite_gradients": all_finite_gradients,
        "gradient_details": details,
    })
    if not reference_connected:
        result["reason"] = "reference_has_no_active_parameter_dependency"
        return result
    result["passed"] = bool(loss_passed and all_gradients_passed)
    result["status"] = "pass" if result["passed"] else "fail"
    result["reason"] = None if result["passed"] else "loss_or_gradient_mismatch"
    return result
