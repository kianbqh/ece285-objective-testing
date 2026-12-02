"""The interface an E2 adapter implements. The checks talk to a library only through these methods.

The runner (run_e2.py) supplies the probe: images from the same selection as E1, fixed noise, and for the DDPM
fixed timesteps, all in float64 by default. The adapter turns them into the library's own calls. Everything the
adapter needs from the library is what Table 1 of the midterm lists under "Needs from the code".

Each method is tagged with the check that needs it, so the porting time can be split by check:
    [C1]  needed for the relation tests (decoder rule, encoder rule, fixed-x_t rule)
    [M]   needed for the reference check
    [both] needed by both

An adapter must not change the library's loss code. It may set configuration flags, seed or replace random
draws, and wrap calls.
"""
from __future__ import annotations

from typing import Any, Mapping

from torch import Tensor


class VAEAdapter:
    """beta-VAE target. Declared objective: R + beta K, with the library's own reconstruction convention."""

    family = "vae"
    declared_beta: float = 0.7  # [both] set in setup() if the settings change it

    def setup(self, seed: int, x: Tensor, noise: Tensor, settings: Mapping[str, Any]) -> None:
        """[both] Build the model with torch.manual_seed(seed) already applied, in x's dtype and device.

        x: [B, 1, 28, 28] MNIST images in [0, 1]. noise: [B, latent_dim] standard normal draws that every forward
        pass below must use as the reparameterization noise. settings: library options for this probe (for
        example the reconstruction loss), so that clean-code runs can vary them.
        """
        raise NotImplementedError

    def parameters(self) -> list[Tensor]:
        """[both] All trainable parameters."""
        raise NotImplementedError

    def forward_at_beta(self, beta: float) -> dict:
        """[C1] The library's training loss at this beta, with the fixed noise:
        {"loss": scalar tensor, "outputs": {"mu": [B, d], "logvar": [B, d]}} from the library's own forward pass."""
        raise NotImplementedError

    def encoder_parameters(self) -> list[Tensor]:
        """[C1] Parameters of q(z|x)."""
        raise NotImplementedError

    def decoder_parameters(self) -> list[Tensor]:
        """[C1] Parameters of p(x|z)."""
        raise NotImplementedError

    def candidate(self) -> dict:
        """[M] The library's training loss at declared_beta with the fixed noise, and the outputs the reference
        needs: {"loss": scalar tensor, "outputs": {...}}."""
        raise NotImplementedError

    def reference_loss(self, outputs: Mapping[str, Tensor]) -> Tensor:
        """[M] The declared objective computed independently of the library's loss code, from the outputs
        returned by candidate(), at declared_beta. It must match the library's documented conventions
        (reconstruction term, reductions)."""
        raise NotImplementedError


class DDPMAdapter:
    """epsilon-prediction DDPM target. Declared objective: weighted mean over the batch of the per-example mean
    squared error between the prediction and eps, with x_t = a_t x0 + s_t eps under the linear schedule
    (beta from 1e-4 to 0.02, 1000 steps) that rules.declared_schedule computes."""

    family = "ddpm"

    def setup(self, seed: int, x0: Tensor, noise: Tensor, t: Tensor, settings: Mapping[str, Any]) -> None:
        """[both] Build the diffusion model with torch.manual_seed(seed) already applied, in x0's dtype and device.

        x0: [B, 3, 32, 32] CIFAR-10 images in [-1, 1]. noise: like x0. t: [B] integer timesteps.
        """
        raise NotImplementedError

    def parameters(self) -> list[Tensor]:
        """[both] All trainable parameters."""
        raise NotImplementedError

    def candidate_call(self, x0: Tensor, noise: Tensor, t: Tensor) -> dict:
        """[both] The library's training loss for these inputs: {"loss": scalar, "prediction": network output,
        "xt": the tensor actually fed to the network, in the same space as x0}. x0 and noise are in [-1, 1]
        units; the adapter converts them if the library normalizes internally."""
        raise NotImplementedError

    def declared_weights(self, t: Tensor) -> Tensor:
        """[both] The declared per-example weights [B] (ones for plain epsilon MSE)."""
        raise NotImplementedError

    def reference_loss(self, prediction: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """[M] The declared objective from the network's prediction, computed independently of the library."""
        raise NotImplementedError
