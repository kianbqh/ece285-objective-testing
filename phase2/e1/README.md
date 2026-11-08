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
| `test_e1.py` | CPU smoke test: every variant against its prediction on synthetic images (impl. A, seed 17) |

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

## Scope

The two implementations share loss code, and the errors are planted by us. Seeds and implementations are repeated
probes of 16 variants, not 96 independent errors. A synthetic-data CPU pass of `test_e1.py` is not a substitute for
the float64 CUDA run on MNIST/CIFAR-10.
