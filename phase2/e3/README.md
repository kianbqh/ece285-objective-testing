# E3: behavior of the correct and KL-omitted VAEs

Third experiment in the mid-term plan (Section "Behavior experiment (E3)"). It asks what the `kl_omitted` error
does to a trained model, separately from whether a check detects it. This branch is standalone on `main`. It reuses
the frozen pilot model `pilot-week1/vae_models.py` (MLPVAE A, 8 latent dimensions) and does not import the earlier
`exp/p206-kl-omitted-vae` code. That code follows the same design and was the starting point for this version.

| File | Content |
|---|---|
| `run_e3.py` | Paired training, the shared evaluator, checkpoints and images |
| `summarize_e3.py` | Paired endpoint tables, curves, prior-sample and reconstruction panels |
| `test_e3.py` | CPU smoke tests: split, pairing, evaluator, end-to-end run on synthetic images |
| `dsmlp_e3.sh` | Batch-job wrapper for DSMLP (train, then summarize) |

## Design (frozen before the main run)

- **Data:** MNIST training images split 55,000 train / 5,000 validation by a fixed permutation (split seed 285).
  The official 10,000 test images are scored once per model, after training. Pixels are in [0, 1] and not
  binarized, with a Bernoulli NLL as in the pilot.
- **Versions:** `canonical` trains on R + 0.7K, the declared objective. `kl_omitted` trains on R only.
- **Pairing:** seeds 17, 29 and 43. Both versions of a seed start from the same parameters (checked by a SHA-256
  of the initial state, recorded in `COMPLETED.json`). They also see the same minibatch order (CPU generator, seed)
  and the same reparameterization noise (CPU generator, seed + 100000).
- **Training:** float32, Adam lr 1e-3, batch 64, 5,000 steps, no early stopping; the final step is compared. A
  non-finite loss is recorded as a divergence at that step and kept as a result.
- **Evaluator:** one function scores every model.
  - R uses three fixed posterior draws per image. K is the analytic KL. It also reports R + K and R + 0.7K.
  - Active units count dimensions where Var_x(μ) > 0.01 (Burda et al.).
  - The codes are compared with N(0, I) through ‖mean μ‖, the aggregate-posterior variance per dimension
    (Var_x(μ) + E_x[σ²]), the mean posterior std, and the KL from a diagonal Gaussian with those moments to N(0, I).
  - Training losses of the two versions are never compared, since they optimize different objectives.
- **Display:** the same 32 test images, reconstructed at z = μ, and the same 64 prior draws z ~ N(0, I) for every
  model. Every seed is shown.

## Running

```bash
python -m pytest phase2/e3/test_e3.py -q
```

```bash
python phase2/e3/run_e3.py --run-id e3_check_01 --steps 100 --seeds 17 --versions canonical
```

```bash
python phase2/e3/run_e3.py --run-id e3_main_01
```

```bash
python phase2/e3/summarize_e3.py phase2/results/e3/e3_main_01
```

The full run is 6 × 5,000 steps of a 100k-parameter MLP. It takes under a minute on an Apple CPU, so the GPU
time is negligible. On DSMLP, submit it as a batch job from the login node:

```bash
launch-scipy-ml.sh -W ECE285_FA26_002 -g 1 -v 1080ti -B -- /bin/bash "$HOME/private/ECE 285/ece285-objective-testing/phase2/e3/dsmlp_e3.sh"
```

Options: `--device cpu|cuda|cuda:1`, `--seeds`, `--versions`, `--steps`, `--data-root`, `--out-root`. Each run ID
must be new.

## Outputs

`phase2/results/e3/<run-id>/` (git-ignored):

- `run_manifest.json`: git commit and dirty flag, device, torch, configuration, SHA-256 of the sources and of the split
- `split_ids.json`: the train and validation indices
- `e3_runs.json`: per model, the validation history every 500 steps, final validation and test metrics,
  divergence step, training time, and the initial-parameter hash
- `train.log`, `checkpoints/*.pt` (model and optimizer state), `images/recon_*.png`, `images/prior_*.png`
- `COMPLETED.json`: written only when every model has finished, with the pairing check
- From `summarize_e3.py`: `e3_summary.json`, `e3_report.md` (paired tables, Δ = KL-omitted − correct with mean
  and range over seeds), `e3_curves.png/pdf`, `e3_prior_samples.png`, `e3_reconstructions.png`

## Scope

Three paired seeds give a descriptive comparison, with no significance test. The question is whether dropping
the KL changes the code distribution and the samples from the prior, not whether the incorrect model must be worse
on every metric. `kl_omitted` is a reasonable autoencoder objective; it is only incorrect for the declared β-VAE task.
