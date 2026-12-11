# Common interface for the two blind specimens

The loader is local. Import `load` from `target_api.py` and call `load("A")` or `load("B")` in a fresh process. The returned class is the upstream 2-D Gaussian diffusion wrapper. The loader resolves dependencies and bypasses only the package-level initializer. Both model training and native sampling use the code in the selected Git snapshot.

| Component | Common contract |
| --- | --- |
| Denoiser | A torch.nn.Module with integer attributes channels and out_dim (equal for this test), booleans self_condition=False and random_or_learned_sinusoidal_cond=False, and forward(x, t, x_self_cond=None). |
| Construction | Pass denoiser as the first argument, image_size, timesteps, sampling_timesteps, objective, beta_schedule, loss_type, auto_normalize, min_snr_loss_weight, min_snr_gamma. |
| Supported common choices | pred_noise, pred_x0, pred_v, with cosine, sigmoid or linear schedules. With a short chain, choose a schedule that remains numerically valid at that length. Both configurations of the optional weighting switch are available. |
| Public loss | On [0,1] square images in BCHW, model(images) returns the native scalar training loss. |
| Controlled loss | For grayscale images with auto_normalize=True convert [0,1] to [-1,1] before calling p_losses(images_internal, timesteps, noise=known_noise). Conditional diagnostics can supply identical timesteps and noise. |
| Sampling | sample(batch_size=N) uses the native sampler. sampling_timesteps=timesteps uses the full ancestral chain. A shorter chain uses DDIM, with default eta=0. With auto_normalize=True the returned image scale is [0,1]. |

Use the project GPU interpreter at pilot-week1/.venv/Scripts/python.exe. The loader appends the existing project dependency directory .local/e2-env/site. Keep each opaque tree read-only, and do not inspect its source or the custody directory before freezing a verdict.
