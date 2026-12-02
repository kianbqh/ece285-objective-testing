"""Connect the frozen E1 checks to lucidrains GaussianDiffusion at c8155b1."""

import torch

from adapter_api import DDPMAdapter
from math_baselines import ddpm_reference_loss


class Adapter(DDPMAdapter):
    def setup(self, seed, x0, noise, t, settings):
        # The runner selects a fresh upstream source tree before this import.
        from denoising_diffusion_pytorch import GaussianDiffusion, Unet

        if settings:
            raise ValueError(f"The frozen lucidrains configuration takes no overrides: {settings}")

        self.dtype = x0.dtype
        network = Unet(dim=16, dim_mults=(1, 2), channels=3, self_condition=False,
                       dropout=0.0, flash_attn=False).to(device=x0.device, dtype=x0.dtype)
        # Upstream builds its sinusoidal embedding with integer times and the default
        # floating dtype. Cast its output at the boundary with the float64 linear layer.
        network.time_mlp[0].register_forward_hook(
            lambda _module, _inputs, embedding: embedding.to(dtype=x0.dtype)
        )
        self.diffusion = GaussianDiffusion(
            network, image_size=32, timesteps=1000, objective="pred_noise",
            beta_schedule="linear", auto_normalize=False, offset_noise_strength=0.0,
            min_snr_loss_weight=False, immiscible=False,
        ).to(device=x0.device)  # retain the library's native float32 schedule buffers

    def parameters(self):
        return list(self.diffusion.parameters())

    def declared_weights(self, t):
        return torch.ones_like(t, dtype=self.dtype)

    def candidate_call(self, x0, noise, t):
        observed = []

        def capture(_network, inputs, prediction):
            observed.append((inputs[0], prediction))

        # The upstream public forward accepts fixed timesteps and q-sampling noise.
        # Capturing the actual denoiser call keeps the reference gradient attached
        # even when the candidate disconnects the prediction later in its own loss.
        with self.diffusion.model.register_forward_hook(capture):
            loss = self.diffusion(x0, times=t, noise=noise)
        if len(observed) != 1:
            raise RuntimeError(f"Expected one denoiser call, observed {len(observed)}")
        xt, prediction = observed[0]
        return {"loss": loss, "xt": xt, "prediction": prediction}

    def reference_loss(self, prediction, noise, t):
        return ddpm_reference_loss(prediction, noise, t, self.declared_weights(t))
