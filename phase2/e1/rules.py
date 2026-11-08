"""Relation rules for E1 (midterm report, Section 3.2), standalone on main.

Three rules, each returning the outcome of one relation test (Algorithm 1):

* ``vae_decoder_rule``  -- decoder invariance, eq. (3)
* ``vae_encoder_rule``  -- encoder beta-response, eq. (5)
* ``ddpm_fixed_xt_rule`` -- fixed-x_t gradient response, eq. (4)

Every rule reports both a *raw* status (pass/fail of the residual test alone,
which is what the pilot C0 rules reported) and a *power-checked* status, where
a pass is downgraded to ``insufficient_evidence`` when the test could not have
failed. C0 uses the raw status; C1 uses the power-checked status.

Outcomes: pass, fail, insufficient_evidence, not_applicable, inconclusive,
execution_failure. A fail is never downgraded. Exceptions and non-finite values
are execution failures, not detections.

This module does not import the pilot ``contracts.py``; the DDPM schedule and
the reference KL are computed here, independently of the candidate code.
"""

from __future__ import annotations

import math
import traceback
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from torch import Tensor

ATOL = 1e-7
RTOL = 1e-5
BETA_1 = 0.2
BETA_2 = 1.3
DDPM_DELTA_SCALE = 0.03
DDPM_INPUT_TOL = 1e-8

PASS = "pass"
FAIL = "fail"
INSUFFICIENT = "insufficient_evidence"
NOT_APPLICABLE = "not_applicable"
INCONCLUSIVE = "inconclusive"
EXECUTION_FAILURE = "execution_failure"
PASS_WITH_GAPS = "pass_with_gaps"


# ---------------------------------------------------------------- helpers

def active_parameters(params: Iterable[Tensor]) -> list[Tensor]:
    """Unique (tied parameters counted once) parameters with requires_grad."""
    unique = list({id(p): p for p in params}.values())
    return [p for p in unique if p.requires_grad]


def gradients(loss: Tensor, params: Sequence[Tensor]) -> list[Tensor]:
    """Gradients of ``loss`` w.r.t. ``params``; unused parameters get zeros."""
    if not params:
        return []
    if not loss.requires_grad:
        return [torch.zeros_like(p) for p in params]
    gs = torch.autograd.grad(loss, list(params), allow_unused=True, retain_graph=True)
    return [torch.zeros_like(p) if g is None else g for p, g in zip(params, gs)]


def flatten(tensors: Sequence[Tensor]) -> Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def l2(v: Tensor) -> float:
    return float(torch.linalg.vector_norm(v))


def _all_finite(*vectors: Tensor) -> bool:
    return all(bool(torch.isfinite(v).all()) for v in vectors)


def _decide(
    delta_obs: Tensor,
    delta_exp: Tensor,
    g1: Tensor,
    g2: Tensor,
    power: str,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    """Decision rule of Section 3.2 on flattened vectors.

    ``power`` selects the no-power condition:
      "zero_gradients": both compared gradients have norm <= atol (eq. 3);
      "response": ||delta_exp|| <= atol + rtol * max(||g1||, ||g2||) (eqs. 4, 5).
    """
    if not _all_finite(delta_obs, delta_exp, g1, g2):
        return {"status": EXECUTION_FAILURE, "raw_status": EXECUTION_FAILURE,
                "reason": "non_finite_gradient"}
    err = l2(delta_obs - delta_exp)
    n_obs, n_exp, n_g1, n_g2 = l2(delta_obs), l2(delta_exp), l2(g1), l2(g2)
    tol = atol + rtol * max(n_obs, n_exp)
    raw = PASS if err <= tol else FAIL
    if power == "zero_gradients":
        no_power = n_g1 <= atol and n_g2 <= atol
    elif power == "response":
        no_power = n_exp <= atol + rtol * max(n_g1, n_g2)
    else:
        raise ValueError(f"unknown power condition {power!r}")
    status = INSUFFICIENT if (raw == PASS and no_power) else raw
    return {
        "status": status,
        "raw_status": raw,
        "no_power": bool(no_power),
        "residual_l2": err,
        "tolerance": tol,
        "relative_residual": err / max(n_obs, n_exp, 1e-300),
        "delta_obs_l2": n_obs,
        "delta_exp_l2": n_exp,
        "g1_l2": n_g1,
        "g2_l2": n_g2,
        "atol": atol,
        "rtol": rtol,
    }


def _guard(rule: str, body: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        result = body()
    except Exception as exc:  # execution failures are recorded, not raised
        result = {"status": EXECUTION_FAILURE, "raw_status": EXECUTION_FAILURE,
                  "reason": "exception", "error": repr(exc),
                  "traceback": traceback.format_exc()}
    result["rule"] = rule
    return result


def _not_applicable(reason: str) -> dict[str, Any]:
    return {"status": NOT_APPLICABLE, "raw_status": NOT_APPLICABLE, "reason": reason}


def _finite_scalar(*losses: Tensor) -> bool:
    return all(math.isfinite(float(l.detach())) for l in losses)


# ---------------------------------------------------------------- VAE rules

def reference_kl(mu: Tensor, logvar: Tensor) -> Tensor:
    """K_ref = (1/B) sum_i 0.5 sum_j (mu^2 + e^v - 1 - v), from our own code."""
    kl = 0.5 * (mu.square() + logvar.exp() - 1.0 - logvar)
    return kl.flatten(start_dim=1).sum(dim=1).mean()


def vae_decoder_rule(
    loss_at_beta: Callable[[float], Tensor],
    decoder_params: Iterable[Tensor],
    beta1: float = BETA_1,
    beta2: float = BETA_2,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> dict[str, Any]:
    """Eq. (3): grad_theta L(beta2) - grad_theta L(beta1) = 0."""
    def body() -> dict[str, Any]:
        params = active_parameters(decoder_params)
        if not params:
            return _not_applicable("no_active_decoder_parameters")
        l1, l2_ = loss_at_beta(beta1), loss_at_beta(beta2)
        if not _finite_scalar(l1, l2_):
            return {"status": EXECUTION_FAILURE, "raw_status": EXECUTION_FAILURE,
                    "reason": "non_finite_loss"}
        g1, g2 = flatten(gradients(l1, params)), flatten(gradients(l2_, params))
        out = _decide(g2 - g1, torch.zeros_like(g1), g1, g2, "zero_gradients", atol, rtol)
        out.update({"beta1": beta1, "beta2": beta2, "active_tensors": len(params),
                    "active_scalars": int(g1.numel())})
        return out
    return _guard("vae_decoder_invariance", body)


def vae_encoder_rule(
    forward_at_beta: Callable[[float], Mapping[str, Any]],
    encoder_params: Iterable[Tensor],
    beta1: float = BETA_1,
    beta2: float = BETA_2,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> dict[str, Any]:
    """Eq. (5): grad_phi L(beta2) - grad_phi L(beta1) = (beta2 - beta1) grad_phi K_ref.

    ``forward_at_beta(beta)`` must return ``{"loss": scalar, "outputs": {"mu", "logvar"}}``
    from the candidate's own forward pass. K_ref is computed by ``reference_kl``.
    """
    def body() -> dict[str, Any]:
        params = active_parameters(encoder_params)
        if not params:
            return _not_applicable("no_active_encoder_parameters")
        first, second = forward_at_beta(beta1), forward_at_beta(beta2)
        l1, l2_ = first["loss"], second["loss"]
        if not _finite_scalar(l1, l2_):
            return {"status": EXECUTION_FAILURE, "raw_status": EXECUTION_FAILURE,
                    "reason": "non_finite_loss"}
        outputs = first["outputs"]
        k_ref = reference_kl(outputs["mu"], outputs["logvar"])
        g1, g2 = flatten(gradients(l1, params)), flatten(gradients(l2_, params))
        g_k = flatten(gradients(k_ref, params))
        out = _decide(g2 - g1, (beta2 - beta1) * g_k, g1, g2, "response", atol, rtol)
        out.update({"beta1": beta1, "beta2": beta2, "k_ref": float(k_ref.detach()),
                    "grad_k_ref_l2": l2(g_k), "active_tensors": len(params),
                    "active_scalars": int(g1.numel())})
        return out
    return _guard("vae_encoder_beta_response", body)


# ---------------------------------------------------------------- DDPM rule

def declared_schedule(t: Tensor, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
    """a_t = sqrt(abar_t), s_t = sqrt(1 - abar_t) for the declared linear schedule.

    Computed with log1p/cumsum rather than the candidate's cumprod, so it does
    not share code with the implementation under test.
    """
    betas = torch.linspace(1e-4, 0.02, 1000, dtype=dtype, device=device)
    abar = torch.exp(torch.cumsum(torch.log1p(-betas), 0))[t.to(device=device, dtype=torch.long)]
    abar = abar.reshape(-1, 1, 1, 1)
    return abar.sqrt(), (1.0 - abar).sqrt()


def ddpm_delta(x0: Tensor, seed: int, scale: float = DDPM_DELTA_SCALE) -> Tensor:
    """delta = 0.03 clip(z, -2, 2) * 1[|x0| < 0.9], z ~ N(0, I) from its own generator."""
    generator = torch.Generator(device=x0.device).manual_seed(seed)
    z = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    return scale * z.clamp(-2, 2) * (x0.abs() < 0.9)


def ddpm_fixed_xt_rule(
    candidate_call: Callable[[Tensor, Tensor, Tensor], Mapping[str, Tensor]],
    x0: Tensor,
    noise: Tensor,
    t: Tensor,
    params: Iterable[Tensor],
    weights: Tensor,
    delta_seed: int,
    atol: float = ATOL,
    rtol: float = RTOL,
    input_tol: float = DDPM_INPUT_TOL,
    delta_scale: float = DDPM_DELTA_SCALE,
) -> dict[str, Any]:
    """Eq. (4): grad l(T_delta) - grad l = -(2/N) grad sum_i w_ti <eps_theta(x_ti, t_i), delta_i>.

    ``candidate_call(x0, eps, t)`` must return ``{"loss", "prediction", "xt"}``,
    where ``xt`` is the tensor actually fed to the network. ``weights`` are the
    declared per-example weights [B], computed outside the candidate.
    """
    def body() -> dict[str, Any]:
        active = active_parameters(params)
        if not active:
            return _not_applicable("no_active_parameters")
        a, s = declared_schedule(t, x0.dtype, x0.device)
        delta = ddpm_delta(x0, delta_seed, delta_scale)
        x0_shift, eps_shift = x0 - (s / a) * delta, noise + delta
        first = candidate_call(x0, noise, t)
        second = candidate_call(x0_shift, eps_shift, t)
        expected_xt = a * x0 + s * noise
        input_residual = max(float((first["xt"] - second["xt"]).abs().max()),
                             float((first["xt"] - expected_xt).abs().max()))
        common = {"input_max_residual": input_residual, "input_tol": input_tol,
                  "delta_l2": l2(delta), "delta_scale": delta_scale,
                  "delta_seed": delta_seed, "active_tensors": len(active)}
        if not math.isfinite(input_residual):
            return {"status": INCONCLUSIVE, "raw_status": INCONCLUSIVE,
                    "reason": "network_input_not_finite", **common}
        if not _finite_scalar(first["loss"], second["loss"]):
            return {"status": EXECUTION_FAILURE, "raw_status": EXECUTION_FAILURE,
                    "reason": "non_finite_loss", **common}
        # Gradients are computed even when the precondition fails, so the stored
        # norms can be rescored offline at a looser input tolerance (float32).
        g1 = flatten(gradients(first["loss"], active))
        g2 = flatten(gradients(second["loss"], active))
        n = x0.numel()  # N = B * P
        w = weights.to(dtype=x0.dtype, device=x0.device).reshape(-1, 1, 1, 1)
        probe = (first["prediction"] * delta * w).sum()
        expected = (-2.0 / n) * flatten(gradients(probe, active))
        out = _decide(g2 - g1, expected, g1, g2, "response", atol, rtol)
        out.update(common)
        out["active_scalars"] = int(g1.numel())
        if input_residual > input_tol and out["status"] != EXECUTION_FAILURE:
            out.update({"status": INCONCLUSIVE, "raw_status": INCONCLUSIVE,
                        "reason": "network_input_not_preserved"})
        return out
    return _guard("ddpm_fixed_xt_response", body)


# ---------------------------------------------------------------- suites

def aggregate(statuses: Sequence[str]) -> str:
    """C1 combination: fail if any rule fails, pass only if every applicable
    rule passes, otherwise pass_with_gaps. All rules n/a -> not_applicable."""
    applicable = [s for s in statuses if s != NOT_APPLICABLE]
    if not applicable:
        return NOT_APPLICABLE
    if FAIL in applicable:
        return FAIL
    if all(s == PASS for s in applicable):
        return PASS
    return PASS_WITH_GAPS


# ---------------------------------------------------------------- offline rescoring

_POWER = {"vae_decoder_invariance": "zero_gradients",
          "vae_encoder_beta_response": "response",
          "ddpm_fixed_xt_response": "response"}


def rescore(record: Mapping[str, Any], atol: float, rtol: float,
            input_tol: float | None = None) -> tuple[str, str]:
    """Re-apply the decision rule to a stored rule record at other tolerances.

    Returns (raw_status, power_checked_status). Uses only the stored norms, so
    it reproduces ``_decide`` exactly at the run-time tolerances. Records that
    never reached the decision (n/a, execution failure) keep their status. A
    DDPM record is inconclusive when its input residual exceeds ``input_tol``
    (default: the tolerance used at run time).
    """
    status = record.get("status")
    if "residual_l2" not in record:
        return record.get("raw_status", status), status
    if input_tol is None:
        input_tol = record.get("input_tol", math.inf)
    if record.get("input_max_residual", 0.0) > input_tol:
        return INCONCLUSIVE, INCONCLUSIVE
    n_obs, n_exp = record["delta_obs_l2"], record["delta_exp_l2"]
    n_g1, n_g2 = record["g1_l2"], record["g2_l2"]
    raw = PASS if record["residual_l2"] <= atol + rtol * max(n_obs, n_exp) else FAIL
    if _POWER[record["rule"]] == "zero_gradients":
        no_power = n_g1 <= atol and n_g2 <= atol
    else:
        no_power = n_exp <= atol + rtol * max(n_g1, n_g2)
    return raw, (INSUFFICIENT if raw == PASS and no_power else raw)
