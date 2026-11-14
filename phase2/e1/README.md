# E1: coverage of S, M, C0, the encoder rule, and C1

First phase of the plan in the mid-term report (Section 5, "E1 (coverage)"). It runs every check on the
16-variant catalog (4 correct + 4 incorrect per family) with both local implementations (A, B) and seeds
17, 29, 43, i.e. 2 × 2 × 8 × 3 = 96 evaluations, and compares each outcome with the predictions in Table 1.

This branch is standalone on `main`. It reuses the frozen pilot candidates (`pilot-week1/vae_models.py`,
`pilot-week1/ddpm_models.py`) and the pilot reference M (`pilot-week1/math_baselines.py`) without changing
them. The relation rules are reimplemented here with power checks, and they do not import the pilot's
`contracts.py` or the C1 code on `feat/p202-encoder-beta-portable`.

| File | Content |
|---|---|
| `rules.py` | Decoder invariance (eq. 3), encoder β-response (eq. 5), fixed-x_t response (eq. 4), decision rule, power checks, C1 aggregation |
| `predictions.py` | Table 1 predictions, frozen before the run |
| `run_e1.py` | Runner, summary, and observed coverage table |
| `test_e1.py` | CPU smoke tests: every variant against its prediction on synthetic images, sweep conditions, rescoring, forced-prior state |
| `sweep_e1.py` | Large sweep (L1–L4 below), resumable and shardable |
| `checkpoints.py` | Canonical-loss training snapshots and the `forced_prior` state for L2 |

## Checks and outcomes

| Column | What runs | Status |
|---|---|---|
| S-finite | finite loss and gradients, gradient norm > 1e-12 | pass / fail |
| S-grad | `gradcheck` on 8 dense ±1 parameter directions (eps 1e-6, atol 1e-4, rtol 1e-3) | pass / fail |
| M | pilot reference loss on the candidate's outputs; loss value and element-wise gradients (atol 1e-7, rtol 1e-5) | pass / fail / inconclusive |
| C0 | pilot rules (decoder rule for VAE, fixed-x_t rule for DDPM) **without** power checks | pass / fail / inconclusive |
| Enc. | encoder rule alone, with its power check | pass / fail / insufficient_evidence / not_applicable |
| C1 | power-checked decoder rule + encoder rule (VAE), power-checked fixed-x_t rule (DDPM) | fail if any rule fails; pass if every applicable rule passes; otherwise `pass_with_gaps` |

Relation rules use atol 1e-7, rtol 1e-5, β₁ = 0.2, β₂ = 1.3, and tol = atol + rtol·max(‖Δobs‖, ‖Δexp‖).
The DDPM perturbation uses seed + 2000 and the gradcheck directions seed + 1000, as in the pilot. Exceptions and
non-finite values are `execution_failure` and never count as detections.

## Running on the CUDA machine

Set up the environment and data as in the top-level README (`scripts/prepare_assets.py`), then from the repo root:

```bash
python -m pytest phase2/e1/test_e1.py -q          # CPU smoke test, about a minute
python phase2/e1/run_e1.py --run-id e1_cuda_<date>_01
```

Useful options: `--device cuda:1`, `--family vae`, `--implementation a`, `--seed 17`, `--case kl_omitted`
(each repeatable), `--data-root`, `--out-root`. `--resummarize <run dir>` rebuilds the summary from `e1.jsonl`.
Each run ID must be new; the runner refuses to overwrite an existing directory.

## Outputs

`phase2/results/e1/<run-id>/` (git-ignored):

- `run_manifest.json`: git commit and dirty flag, torch/CUDA/GPU, settings, SHA-256 of every source file used
- `e1.jsonl`: one row per evaluation with every check's full record and timings
- `e1.csv`: one status per check per evaluation
- `summary.json`: status counts by label, per-variant statuses, every cell that differs from Table 1, and the
  ablation (incorrect variants detected on all probes, on some probes, missed; correct variants with false alarms)
- `coverage_table.md`: the observed version of Table 1, ready to compare with the report
- `COMPLETED.json`: written only when the loop finishes

Commit only the light files you want to share (for example `summary.json`, `coverage_table.md`, `e1.csv`,
`run_manifest.json`) with `git add -f`, after checking them.

## Large sweep (`sweep_e1.py`)

The sweep runs the same checks through the same `evaluate` function, with random images and noise per seed
(seed bases 10000/20000/30000/40000, so they never reuse the E1 seeds 17/29/43).

| Part | What varies | Probes (default) | Question |
|---|---|---:|---|
| L1 | 50 seeds, random init, float64, with gradcheck | 1,600 | Detection and false-alarm rates with 95% Wilson intervals |
| L2 | Trained checkpoints (step 0/100/1000/5000, canonical loss, float32 Adam 1e-3, batch 64, seed 285) and VAE `forced_prior`; 10 seeds, with gradcheck | 1,440 | Do the outcomes hold away from random init? Does the encoder power check fire when every posterior equals the prior? |
| L3 | One change at a time: batch 1/2/16/64; DDPM timesteps early/late/spread/random, δ scale 0.001/0.3; VAE β pairs (0.3,0.7), (0,1), (1,10), (0.69,0.71); 10 seeds, no gradcheck | 2,880 | Where do rules lose power or break tolerance? |
| L4 | float64, float32, float32+TF32; 20 seeds, no gradcheck | 1,920 | False alarms and detections across a tolerance grid outside float64 |

`forced_prior` zeroes the VAE posterior heads of the step-5000 checkpoint, so μ = 0 and log σ² = 0 for every
input and ∇φK_ref = 0 exactly. The encoder rule should then report insufficient evidence (Proposition 1 caveat).
L4 stores the norms of every rule test, so `summary.json` rescores C0/Enc./C1 offline on six (atol, rtol) pairs;
M is scored on five pairs inside each probe. float32 runs use 1e-5/1e-3 and an input tolerance of 1e-5 for their
primary status, as in the report.

```bash
python phase2/e1/sweep_e1.py --run-id sweep_01 --dry-run          # probe counts
python phase2/e1/sweep_e1.py --run-id calib --scale 0.1           # ~800 probes; read the ETA it prints
python phase2/e1/sweep_e1.py --run-id sweep_01                    # everything, ~7,840 probes
```

The runner prints elapsed time and an ETA every 25 probes. Run the calibration first and pick `--scale` so the full
run fits the time you have (`--only L1 --only L4` runs parts). Re-running the same `--run-id` resumes and skips
finished probes. For several GPUs, train the checkpoints once, then start one shard per GPU:

```bash
python phase2/e1/sweep_e1.py --run-id sweep_01 --train-only
```

```bash
python phase2/e1/sweep_e1.py --run-id sweep_01 --shard 0/2 --device cuda:0
```

```bash
python phase2/e1/sweep_e1.py --run-id sweep_01 --shard 1/2 --device cuda:1
```

```bash
python phase2/e1/sweep_e1.py --run-id sweep_01 --summarize
```

Outputs in `phase2/results/e1_sweep/<run-id>/`: `sweep.shard<k>of<n>.jsonl` (one row per probe, with its config),
`manifests/` (one per invocation), `summary.json`, and `sweep_report.md` (per-part status tables, L1 intervals,
`≠T1` marks against Table 1, the L4 tolerance grid, and DDPM input residuals). Checkpoints go to
`phase2/results/e1_sweep/checkpoints/` and are reused across runs.

## Scope

The two implementations share loss code, and the errors are planted by us. Seeds and implementations are repeated
probes of 16 variants, not 96 independent errors; the same holds for the thousands of sweep probes, which measure how
stable each outcome is, not how many errors a check finds. A synthetic-data CPU pass of `test_e1.py` is not a substitute for
the float64 CUDA run on MNIST/CIFAR-10.
