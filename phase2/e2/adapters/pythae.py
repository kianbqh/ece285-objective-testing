"""Run the pinned Pythae BetaVAE's own forward and loss on a fixed MNIST probe."""

from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from adapter_api import VAEAdapter
from rules import reference_kl


class _ReplayNormal(TorchFunctionMode):
    """Supply the probe's one normal draw while Pythae executes its reparameterization."""

    def __init__(self, noise):
        self.noise = noise
        self.draws = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.randn_like:
            template = args[0]
            if self.draws or kwargs or (template.shape, template.dtype, template.device) != (
                self.noise.shape, self.noise.dtype, self.noise.device
            ):
                raise RuntimeError("Unexpected Pythae normal draw during the fixed probe")
            self.draws += 1
            return self.noise
        return func(*args, **(kwargs or {}))


class Adapter(VAEAdapter):
    def setup(self, seed, x, noise, settings):
        # The runner puts one clean or injected source tree first on sys.path per process.
        from pythae.models.beta_vae import BetaVAE, BetaVAEConfig

        unexpected = set(settings) - {"beta", "latent_dim", "reconstruction_loss"}
        if unexpected:
            raise ValueError(f"Unsupported Pythae settings: {sorted(unexpected)}")
        self.x, self.noise = x, noise
        self.declared_beta = float(settings.get("beta", 0.7))
        self.reconstruction = settings.get("reconstruction_loss", "mse")
        latent_dim = settings.get("latent_dim", noise.shape[1])
        if noise.shape != (x.shape[0], latent_dim):
            raise ValueError("The fixed noise must match the batch and latent dimensions")
        config = BetaVAEConfig(input_dim=tuple(x.shape[1:]), latent_dim=latent_dim,
                               beta=self.declared_beta, reconstruction_loss=self.reconstruction)
        self.model = BetaVAE(config).to(x).eval()

    def parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def forward_at_beta(self, beta):
        # BetaVAE returns the reconstruction; capture its posterior from the same forward graph.
        posterior = []
        draw = _ReplayNormal(self.noise)
        with self.model.encoder.register_forward_hook(lambda m, inputs, out: posterior.append(out)):
            with patch.object(self.model, "beta", beta), draw:
                result = self.model({"data": self.x})
        if len(posterior) != 1 or draw.draws != 1:
            raise RuntimeError("Expected one encoder output and one latent draw from BetaVAE.forward")
        return {"loss": result.loss, "outputs": {"mu": posterior[0].embedding,
                "logvar": posterior[0].log_covariance, "recon": result.recon_x}}

    def encoder_parameters(self):
        return [p for p in self.model.encoder.parameters() if p.requires_grad]

    def decoder_parameters(self):
        return [p for p in self.model.decoder.parameters() if p.requires_grad]

    def candidate(self):
        return self.forward_at_beta(self.declared_beta)

    def reference_loss(self, outputs):
        recon = outputs["recon"]
        if self.reconstruction == "mse":
            total = 0.5 * (recon - self.x).square().sum()
        elif self.reconstruction == "bce":
            total = F.binary_cross_entropy(recon, self.x, reduction="sum")
        else:
            raise ValueError(f"Unknown reconstruction convention: {self.reconstruction}")
        return total / self.x.shape[0] + self.declared_beta * reference_kl(outputs["mu"], outputs["logvar"])
