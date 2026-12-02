# Clean-checkout reproduction

On November 23, 2026, a fresh, detached Git checkout of `2079772c5dfeb2c97f61f1d50a53ba81f647e5b3` reproduced the five seed-90000 records below. Each version ran in a fresh Python process. The checkout was clean both before and after the run.

The rerun produced [three Pythae probe records](reproduction/pythae.jsonl), [two lucidrains probe records](reproduction/lucidrains.jsonl) and a [field-by-field comparison summary](reproduction/comparison.json). The five repeats use conditions from the original 110 probes and have a separate denominator. Earlier single-seed [adapter development records](../development_seed90000/README.md) are archived separately.

| Library and version | Setting | Mathematical reference | Primary C1 | Secondary DDPM rule |
|---|---|---|---|---|
| Pythae clean | MSE | pass | pass | n/a |
| Pythae clean | BCE | pass | pass | n/a |
| Pythae detached reconstruction | MSE | fail | pass with gaps | n/a |
| lucidrains clean | epsilon prediction | pass | pass with gaps | pass |
| lucidrains target changed to x0 | epsilon prediction | fail | pass with gaps | fail |

The version, settings, seed, source SHA-256, gradient availability and every check verdict matched the corresponding [Pythae records](pythae.jsonl) and [lucidrains records](lucidrains.jsonl). All fields in the three Pythae records matched exactly. The largest absolute difference between corresponding numeric fields in the two DDPM records was `2.89e-15`.

Both runs used the same Windows host, RTX 3080, float64 probes, Python 3.10.11, PyTorch 2.6.0+cu124 and torchvision 0.21.0+cu124. The checkout reused the installed environment, the MNIST/CIFAR-10 cache and the prepared upstream sources. This tests reproduction from clean project code on that environment. Fresh dependency installation and execution on another machine remain unverified. The upstream commits were `6419e21558f2a6abc2da99944bddda846ded30f4` for Pythae and `c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec` for lucidrains.

To repeat the subset, use the [E2 environment and target preparation instructions](../../../e2/README.md), check out the frozen project commit above, and supply the prepared data and source directories. The following shell commands assume an activated Python environment, a new output directory, and absolute paths in `DATA`, `TARGETS` and `OUT`. Run from the checkout root. The first seed used by `--seeds 1` is 90000.

```bash
python phase2/e2/run_e2.py probe --target pythae --version clean --adapter adapters.pythae:Adapter --seeds 1 --device cuda:0 --data-root "$DATA" --targets-dir "$TARGETS" --out "$OUT" --settings '{"latent_dim":8,"reconstruction_loss":"mse"}' '{"latent_dim":8,"reconstruction_loss":"bce"}'
python phase2/e2/run_e2.py probe --target pythae --version detach_recon --adapter adapters.pythae:Adapter --seeds 1 --device cuda:0 --data-root "$DATA" --targets-dir "$TARGETS" --out "$OUT" --settings '{"latent_dim":8,"reconstruction_loss":"mse"}'
for version in clean target_x0; do
  python phase2/e2/run_e2.py probe --target lucidrains --version "$version" --adapter adapters.lucidrains:Adapter --seeds 1 --device cuda:0 --data-root "$DATA" --targets-dir "$TARGETS" --out "$OUT"
done
```

Compare each generated JSONL row by target, version, settings and seed against the corresponding saved row. DDPM's primary `c1.status` and the secondary `secondary_ddpm.rule_status` are separate observations. The [primary run plans](lucidrains_plan.json) record the device and package versions.
