"""Small epsilon-predicting DDPM candidates for the week-one pilot.

All stochastic inputs are supplied by the caller. This module implements models
and loss cases only; it does not implement a correctness checker.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


CORRECT_CASES = (
    "canonical",
    "equivalent_reduction",
    "weighted_mse",
    "microbatch_equivalent",
)
INCORRECT_CASES = (
    "target_x0",
    "reduction_sum",
    "target_bias",
    "detach_pred",
)
CASES = CORRECT_CASES + INCORRECT_CASES
IMPLEMENTATIONS = ("A", "B")


def _validate_case(case: str) -> None:
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}; expected one of {CASES}.")


class SinusoidalTimeEmbedding(nn.Module):
    """Deterministic embedding; buffer follows the model's dtype and device."""

    def __init__(self, dimension: int = 16) -> None:
        super().__init__()
        if dimension < 4 or dimension % 2:
            raise ValueError("The embedding dimension must be even and >= 4.")
        half = dimension // 2
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(half) / (half - 1)
        )
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        angles = t.to(self.frequencies)[:, None] * self.frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class UNetResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(4, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(4, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor, time_embedding: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = hidden + self.time_projection(F.silu(time_embedding))[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return (self.skip(x) + hidden) / math.sqrt(2.0)


class TinyUNet(nn.Module):
    """Implementation A: two resolutions (32/16), with widths 8 and 16."""

    def __init__(self) -> None:
        super().__init__()
        time_dim = 16
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.input_conv = nn.Conv2d(3, 8, 3, padding=1)
        self.encoder = UNetResidualBlock(8, 8, time_dim)
        self.downsample = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.bottleneck = UNetResidualBlock(16, 16, time_dim)
        self.upsample_conv = nn.Conv2d(16, 8, 3, padding=1)
        self.decoder = UNetResidualBlock(16, 8, time_dim)
        self.output_norm = nn.GroupNorm(4, 8)
        self.output_conv = nn.Conv2d(8, 3, 3, padding=1)

    def forward(self, xt: Tensor, t: Tensor) -> Tensor:
        time_embedding = self.time_embedding(t)
        skip = self.encoder(self.input_conv(xt), time_embedding)
        hidden = self.bottleneck(self.downsample(skip), time_embedding)
        hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="nearest")
        hidden = self.upsample_conv(hidden)
        hidden = self.decoder(torch.cat((hidden, skip), dim=1), time_embedding)
        return self.output_conv(F.silu(self.output_norm(hidden)))


class DilatedFiLMBlock(nn.Module):
    """Full-resolution residual block used only by implementation B."""

    def __init__(self, channels: int, time_dim: int, dilation: int) -> None:
        super().__init__()
        self.normalization = nn.GroupNorm(3, channels)
        self.modulation = nn.Linear(time_dim, 2 * channels)
        self.spatial = nn.Conv2d(
            channels, channels, 3, padding=dilation, dilation=dilation
        )
        self.output = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, features: Tensor, time_embedding: Tensor) -> Tensor:
        scale, shift = self.modulation(time_embedding).chunk(2, dim=-1)
        hidden = self.normalization(features)
        hidden = hidden * (1.0 + 0.1 * scale[:, :, None, None])
        hidden = hidden + shift[:, :, None, None]
        hidden = self.spatial(F.silu(hidden))
        hidden = self.output(F.silu(hidden))
        return (features + hidden) / math.sqrt(2.0)


class TinyResidualDenoiser(nn.Module):
    """Implementation B: a width-12 residual denoiser, NOT a second U-Net."""

    def __init__(self) -> None:
        super().__init__()
        self.time_features = nn.Sequential(
            SinusoidalTimeEmbedding(16), nn.Linear(16, 24), nn.SiLU()
        )
        self.stem = nn.Conv2d(3, 12, 3, padding=1)
        self.blocks = nn.ModuleList(
            DilatedFiLMBlock(12, 24, dilation) for dilation in (1, 2, 4)
        )
        self.readout = nn.Sequential(nn.SiLU(), nn.Conv2d(12, 3, 1))

    def forward(self, xt: Tensor, t: Tensor) -> Tensor:
        time_embedding = self.time_features(t)
        features = self.stem(xt)
        for block in self.blocks:
            features = block(features, time_embedding)
        return self.readout(features)


def build_model(implementation: str) -> nn.Module:
    """Construct A or B; the caller controls initialization RNG and placement."""
    implementation = implementation.upper()
    if implementation == "A":
        return TinyUNet()
    if implementation == "B":
        return TinyResidualDenoiser()
    raise ValueError(f"Unknown implementation {implementation!r}; expected A or B.")


def schedule(
    t: Tensor, dtype: torch.dtype, device: torch.device | str
) -> tuple[Tensor, Tensor]:
    """Return sqrt(alpha_bar_t), sqrt(1-alpha_bar_t), shaped [B,1,1,1].

    beta[t] is a 1000-step linear schedule from 1e-4 to 0.02 inclusive.
    alpha_bar[0] includes beta[0]; timestep zero is not a noiseless sample.
    No model, training configuration, RNG, or external checker is consulted.
    """
    if t.ndim != 1:
        raise ValueError("t must have shape [B].")
    if t.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise TypeError("t must have integer dtype.")
    if not dtype.is_floating_point:
        raise TypeError("The schedule requires a floating-point dtype.")
    beta = torch.linspace(1e-4, 0.02, 1000, dtype=dtype, device=device)
    alpha_bar = torch.cumprod(1.0 - beta, dim=0)
    selected = alpha_bar.index_select(0, t.to(device=device, dtype=torch.long))
    return selected.sqrt().reshape(-1, 1, 1, 1), (1.0 - selected).sqrt().reshape(-1, 1, 1, 1)


def declared_weights(
    t: Tensor, case: str, dtype: torch.dtype, device: torch.device | str
) -> Tensor:
    """Declared per-example weights, shape [B]; independent of predictions."""
    _validate_case(case)
    if case == "weighted_mse":
        return 0.5 + t.to(dtype=dtype, device=device) / 999.0
    return torch.ones(t.shape, dtype=dtype, device=device)


def configure_case(model: nn.Module, case: str) -> nn.Module:
    """No model mutations are needed for these loss-only interventions."""
    _validate_case(case)
    return model


def objective_from_prediction(
    pred: Tensor, x: Tensor, noise: Tensor, t: Tensor, case: str
) -> Tensor:
    """Scalar candidate objective, usable with torch.func / finite differences.

    The declared objective is weighted epsilon MSE: first average spatial and
    channel dimensions, then average the batch (not a weight-normalized mean).
    Deliberately incorrect cases implement the named deviations from it.
    """
    _validate_case(case)
    if pred.shape != x.shape or noise.shape != x.shape:
        raise ValueError("prediction, x, and noise must have identical shapes.")
    if t.shape != (x.shape[0],) or x.shape[0] == 0:
        raise ValueError("A nonempty batch and t shaped [B] are required.")

    target = x if case == "target_x0" else noise
    if case == "target_bias":
        target = noise + 0.1
    prediction_for_loss = pred.detach() if case == "detach_pred" else pred
    squared_error = (prediction_for_loss - target).square()
    weights = declared_weights(t, case, dtype=pred.dtype, device=pred.device)

    if case == "equivalent_reduction":
        # The all-element mean is algebraically the same unweighted objective.
        return squared_error.mean()
    if case == "reduction_sum":
        per_example = squared_error.flatten(start_dim=1).sum(dim=1)
    else:
        per_example = squared_error.flatten(start_dim=1).mean(dim=1)
    loss = (weights * per_example).mean()
    if case == "detach_pred":
        # Keep a valid autograd graph, while intentionally giving every model
        # parameter zero gradient. Numerical perturbations still change loss.
        loss = loss + 0.0 * pred.sum()
    return loss


def candidate_loss(
    model: nn.Module, x: Tensor, noise: Tensor, t: Tensor, case: str
) -> dict[str, Tensor]:
    """Evaluate one candidate on caller-provided clean data, noise, and time.

    x is CIFAR-10 data [B,3,32,32] scaled to [-1,1]. No randomness is drawn here.
    microbatch_equivalent really invokes the model on separate batch slices;
    losses are weighted by slice size, including for odd batch sizes.
    """
    _validate_case(case)
    if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
        raise ValueError("x must have shape [B,3,32,32].")
    if x.shape[0] == 0 or noise.shape != x.shape or t.shape != (x.shape[0],):
        raise ValueError("Provide a nonempty batch, matching noise, and t shaped [B].")
    a, s = schedule(t, dtype=x.dtype, device=x.device)
    xt = a * x + s * noise

    if case == "microbatch_equivalent":
        batch_size = x.shape[0]
        microbatch_size = max(1, (batch_size + 1) // 2)
        predictions = []
        losses = []
        for start in range(0, batch_size, microbatch_size):
            stop = min(start + microbatch_size, batch_size)
            prediction_part = model(xt[start:stop], t[start:stop])
            loss_part = objective_from_prediction(
                prediction_part, x[start:stop], noise[start:stop], t[start:stop], case
            )
            predictions.append(prediction_part)
            losses.append(loss_part * ((stop - start) / batch_size))
        prediction = torch.cat(predictions, dim=0)
        loss = torch.stack(losses).sum()
    else:
        prediction = model(xt, t)
        loss = objective_from_prediction(prediction, x, noise, t, case)

    return {"loss": loss, "prediction": prediction, "xt": xt, "t_used": t}
