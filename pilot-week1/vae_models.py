"""Small VAE implementations and explicitly planted cases for the week-one pilot.

This module implements candidates only; it contains no correctness checker.
Call ``configure_case`` before creating an optimizer or a flat parameter vector.
For functional_call, pass its returned outputs to ``objective_from_outputs``.
"""

from __future__ import annotations

from itertools import chain
from typing import Dict, List

import torch
from torch import Tensor, nn
from torch.nn import functional as F


LATENT_DIM = 8
HIDDEN_DIM = 64
IMAGE_SHAPE = (1, 28, 28)
CORRECT_CASES = (
    "canonical",
    "equivalent_reduction",
    "distribution_kl",
    "frozen_encoder",
)
BUG_CASES = ("beta_all", "kl_omitted", "kl_sign", "detach_recon")
CASES = CORRECT_CASES + BUG_CASES


def _validate_case(case: str) -> None:
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}; expected one of {CASES}.")


def _check_inputs(x: Tensor, noise: Tensor) -> None:
    if x.ndim != 4 or tuple(x.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(f"Expected x shaped [B, 1, 28, 28], got {tuple(x.shape)}.")
    if x.shape[0] < 1:
        raise ValueError("The batch must contain at least one image.")
    if tuple(noise.shape) != (x.shape[0], LATENT_DIM):
        raise ValueError(f"Expected noise shaped [B, {LATENT_DIM}], got {tuple(noise.shape)}.")


class _MLPEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Flatten(), nn.Linear(784, HIDDEN_DIM), nn.SiLU())
        self.mean = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.log_variance = nn.Linear(HIDDEN_DIM, LATENT_DIM)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = self.features(x)
        return self.mean(features), self.log_variance(features)


class MLPVAE(nn.Module):
    """Implementation A: separate posterior heads and a dense decoder."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _MLPEncoder()
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM, 784),
            nn.Unflatten(1, IMAGE_SHAPE),
        )

    def forward(self, x: Tensor, noise: Tensor) -> Dict[str, Tensor]:
        _check_inputs(x, noise)
        mu, logvar = self.encoder(x)
        z = mu + torch.exp(0.5 * logvar) * noise
        return {"logits": self.decoder(z), "mu": mu, "logvar": logvar}


class ConvVAE(nn.Module):
    """Implementation B: spatial encoder, joint posterior head, upsampling decoder."""

    def __init__(self) -> None:
        super().__init__()
        self.image_features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
            nn.Conv2d(8, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.posterior_projection = nn.Sequential(
            nn.Linear(16 * 7 * 7, HIDDEN_DIM), nn.Tanh()
        )
        self.posterior_statistics = nn.Linear(HIDDEN_DIM, 2 * LATENT_DIM)
        self.latent_projection = nn.Sequential(
            nn.Linear(LATENT_DIM, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, 16 * 7 * 7),
            nn.SiLU(),
        )
        self.image_decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 8, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(8, 1, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: Tensor, noise: Tensor) -> Dict[str, Tensor]:
        _check_inputs(x, noise)
        spatial = self.image_features(x)
        embedding = self.posterior_projection(spatial.flatten(start_dim=1))
        mu, logvar = self.posterior_statistics(embedding).chunk(2, dim=-1)
        z = torch.add(mu, noise * (logvar * 0.5).exp())
        decoder_features = self.latent_projection(z).reshape(x.shape[0], 16, 7, 7)
        logits = self.image_decoder(decoder_features)
        return {"logits": logits, "mu": mu, "logvar": logvar}


def build_model(implementation: str) -> nn.Module:
    """Build on CPU in the default dtype; the caller owns seeding/device/dtype.

    Canonical identifiers are ``A`` and ``B``; ``mlp`` and ``conv`` are aliases.
    """
    key = implementation.lower()
    if key in ("a", "mlp"):
        return MLPVAE()
    if key in ("b", "conv"):
        return ConvVAE()
    raise ValueError(f"Unknown implementation {implementation!r}; expected A/mlp or B/conv.")


def encoder_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return the encoder block, including parameters frozen for a given case."""
    if isinstance(model, MLPVAE):
        return list(model.encoder.parameters())
    if isinstance(model, ConvVAE):
        return list(chain(
            model.image_features.parameters(),
            model.posterior_projection.parameters(),
            model.posterior_statistics.parameters(),
        ))
    raise TypeError(f"Unsupported VAE type: {type(model).__name__}.")


def decoder_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return the decoder block; it shares no parameters with the encoder."""
    if isinstance(model, MLPVAE):
        return list(model.decoder.parameters())
    if isinstance(model, ConvVAE):
        return list(chain(model.latent_projection.parameters(), model.image_decoder.parameters()))
    raise TypeError(f"Unsupported VAE type: {type(model).__name__}.")


def configure_case(model: nn.Module, case: str) -> None:
    """Set trainability once, before optimizer/functional-parameter setup.

    Only frozen_encoder freezes the encoder. Decoder parameters remain trainable.
    Calling with another case restores encoder trainability; it does not clear
    previously accumulated gradients or an existing optimizer's state.
    """
    _validate_case(case)
    for parameter in encoder_parameters(model):
        parameter.requires_grad_(case != "frozen_encoder")
    for parameter in decoder_parameters(model):
        parameter.requires_grad_(True)


def objective_from_outputs(
    outputs: Dict[str, Tensor],
    x: Tensor,
    case: str,
    beta: float = 0.7,
) -> Tensor:
    """Return a scalar candidate loss without changing model or tensor state.

    Declared objective: batch mean of pixel-summed BCEWithLogits plus beta
    times latent-summed KL(q(z|x) || N(0, I)). The four BUG_CASES each make
    exactly the named deliberate change to this objective.
    """
    _validate_case(case)
    logits, mu, logvar = outputs["logits"], outputs["mu"], outputs["logvar"]

    if case == "equivalent_reduction":
        reconstruction = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / x.shape[0]
        kl = 0.5 * (mu.square() + logvar.exp() - 1.0 - logvar).sum() / x.shape[0]
    else:
        reconstruction = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
        reconstruction = reconstruction.flatten(start_dim=1).sum(dim=1).mean()
        if case == "distribution_kl":
            # An independent library formulation, not the handwritten KL below.
            q = torch.distributions.Independent(
                torch.distributions.Normal(mu, (0.5 * logvar).exp(), validate_args=False), 1
            )
            prior = torch.distributions.Independent(
                torch.distributions.Normal(
                    torch.zeros_like(mu), torch.ones_like(mu), validate_args=False
                ), 1
            )
            kl = torch.distributions.kl_divergence(q, prior).mean()
        else:
            kl = 0.5 * (mu.square() + logvar.exp() - 1.0 - logvar).sum(dim=1).mean()

    if case == "beta_all":
        return beta * (reconstruction + kl)
    if case == "kl_omitted":
        return reconstruction
    if case == "kl_sign":
        return reconstruction - beta * kl
    if case == "detach_recon":
        return reconstruction.detach() + beta * kl
    return reconstruction + beta * kl


def candidate_loss(
    model: nn.Module,
    x: Tensor,
    noise: Tensor,
    case: str,
    beta: float = 0.7,
) -> dict:
    """Evaluate the candidate; configure_case must already have been applied.

    No random numbers are generated here: noise is supplied by the caller.
    """
    _validate_case(case)
    outputs = model(x, noise)
    return {"loss": objective_from_outputs(outputs, x, case, beta), "outputs": outputs}


__all__ = [
    "LATENT_DIM", "HIDDEN_DIM", "IMAGE_SHAPE", "CORRECT_CASES", "BUG_CASES", "CASES",
    "MLPVAE", "ConvVAE", "build_model", "encoder_parameters", "decoder_parameters",
    "configure_case", "objective_from_outputs", "candidate_loss",
]
