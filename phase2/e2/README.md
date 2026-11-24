# External objective testing

The November 23 run exercised Pythae BetaVAE and lucidrains GaussianDiffusion through their original upstream loss functions. The local RTX 3080 executed 100 primary probes plus ten clean BCE checks. Each of the ten target versions ran in a fresh process. The runner checked the imported loss module path and source hash before evaluating it.

[Audited table](../results/e2/external_20261123/audited_table.md) · [Raw records](../results/e2/external_20261123) · [Frozen protocol](AI_ASSISTED_PROTOCOL.md) · [Adapter work record](TIMELOG.md)

| Configuration or error | Mathematical reference M | Relation checks C1 |
|---|---|---|
| Pythae clean, MSE and BCE | All 20 pass | All 20 pass |
| Pythae, 4 injected error types | Flags 4/4 on every seed | Flags 3/4. Detaching reconstruction leaves a zero decoder response and a gap in evidence |
| lucidrains clean and four errors | Clean passes on all ten seeds. All four error types flagged, including a disconnected loss | Primary fixed-input test inconclusive on all 50 probes. At the prespecified secondary input tolerance it passes clean, flags 3/4 and misses the constant target bias |

The DDPM schedule buffers are float32 in upstream code even when the network uses float64. Across the ten seeds the largest input discrepancy per probe ranged from 3.63e-8 to 5.13e-8. The frozen 1e-8 input guard therefore withheld a verdict. Rescoring the same records with a 1e-5 input guard preserved the original gradient thresholds. The suite records a single inconclusive rule as `pass_with_gaps`. The audit reports the underlying rule state. In the external `detach_pred` version the training loss is disconnected for all ten seeds. Its classification as a failed mathematical check includes this trainability error. An additional direct CPU backward call reproduced the native exception. [Witness](../results/e2/external_20261123/cpu_detach_witness.json)

## Reproduce

Install the project's PyTorch pair and [phase two dependencies](../../requirements-phase2.txt) as in the [root README](../../README.md). From the repository root, run the commands below using the active Python environment (PowerShell 7 or a POSIX shell). The full run uses the clean pinned clones plus four one-line mutant copies per library. Output directories must be new for each full target run. Use a shared directory to combine both targets.

```sh
python scripts/prepare_assets.py
python phase2/e2/prepare_targets.py
python phase2/e2/run_e2.py all --target pythae --adapter adapters.pythae:Adapter --device cuda:0 --seeds 10 --settings '{"latent_dim":8,"reconstruction_loss":"mse"}' '{"latent_dim":8,"reconstruction_loss":"bce"}' --out .local/reproduction/e2-run1
python phase2/e2/run_e2.py all --target lucidrains --adapter adapters.lucidrains:Adapter --device cuda:0 --seeds 10 --out .local/reproduction/e2-run1
python phase2/e2/run_e2.py summarize --out .local/reproduction/e2-run1
python phase2/e2/audit_external.py .local/reproduction/e2-run1 --write
```

Use `--device cpu` for a CPU run. For an offline class demo use `python outputs/final/demo.py`. For an offline check of the **published records**, run `python phase2/e2/audit_external.py phase2/results/e2/external_20261123` with standard Python. The audit checks expected settings, versions and seeds, reconciles workers and recomputes strict and secondary fixed-input outcomes from residuals.

## Run details

- Pythae targets upstream commit `6419e21558f2a6abc2da99944bddda846ded30f4`. The MSE objective uses one half times the per-image sum of squared errors, adds beta times per-image KL, and takes the batch mean. Primary beta is 0.7, latent dimension eight and batch size four.
- lucidrains targets `c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec`. It uses the upstream small U-Net with explicit `pred_noise`, a linear 1,000-step schedule and unit weighting. The adapter supplies the actual noise and timesteps and observes the input and prediction at the denoiser. A dtype conversion connects the upstream timestep embedding to the float64 network.
- Both targets use seeds 90000–90009. CIFAR-10 and MNIST come from the project dataset preparation. Official process records identify the frozen runner revision, Python, Torch, device and version-specific elapsed times. The portable [target manifest](../results/e2/external_20261123/targets.json) contains the exact revisions and clean and mutant module digests. [Upstream Pythae loss](https://github.com/clementchadebec/benchmark_VAE/blob/6419e21558f2a6abc2da99944bddda846ded30f4/src/pythae/models/beta_vae/beta_vae_model.py) · [Upstream diffusion loss](https://github.com/lucidrains/denoising-diffusion-pytorch/blob/c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec/denoising_diffusion_pytorch/denoising_diffusion_pytorch.py)
- This run studies AI-assisted porting. A controlled human time comparison remains open. Tests of the local fixture, real-library forward parity, saved GPU rows and independent reruns answer different questions. See the [separate checkout reproduction](../results/e2/external_20261123/reproduction.md).
