# Follow-up experiments (group A)

The CPU follow-ups reuse E1's catalog, probe construction and objective checks, and the saved E3 VAE
checkpoints. See the [first round](../results/followup/followup_01/followup_report.md) and
[second round](../results/followup/round2_01/round2_report.md) for the recorded results.

| File | Experiment | Builds on | Question |
|---|---|---|---|
| `ablation.py` | A1 check ablation | E1 results (no new probes) | Which bugs does each check catch alone, and what is the smallest suite that catches all eight? |
| `baselines.py` | A2 generic unit tests | E1 catalog | What do standard ML sanity checks (init loss, params change, overfit one batch) catch? |
| `diagnose.py` | A4 diagnosis | E1 catalog and probes | Does the gradient say which term is wrong (fitted coefficients, confusion matrix)? |
| `floor.py` | A3 detection floor | E1 checks and tolerances | What is the smallest error M and C1 detect, in float64 and float32? |
| `gmm_fid.py` | A5a GMM sampler, A6 FID | E3 checkpoints | How good are the samples, and does a fitted mixture rescue the KL-omitted model? |
| `fix_at_k.py` | A5b fix at step k | E3 training code | What does catching the KL-omitted error late cost? |
| `realbugs.py` | R1 public formulas | Frozen local MLP VAE | Which published loss formulas match the declared per-image, batch-mean objective when replayed here? |
| `cost.py` | C2 check execution time | E1 models | How much computation does each check use under the recorded hardware and settings? |
| `common.py` | shared setup | | |
| `test_followup.py` | CPU smoke tests on synthetic images | | |
| `dsmlp_followup.sh` | runs everything and writes `followup_report.md` | | |

## Running

```bash
python -m pytest phase2/followup/test_followup.py -q
```

```bash
bash phase2/followup/dsmlp_followup.sh followup_01 e3_cpu_01
```

The second argument is a finished E3 run in `phase2/results/e3/`. A1 reads `phase2/results/e1/*/e1.jsonl` and
`phase2/results/e1_sweep/sweep_01/`. On DSMLP, submit it as a CPU batch job from the login node:

```bash
launch-scipy-ml.sh -W ECE285_FA26_002 -c 4 -m 8 -B -- /bin/bash "$HOME/private/ECE 285/ece285-objective-testing/phase2/followup/dsmlp_followup.sh" followup_01 e3_cpu_01
```

Each script also runs alone with `--out <dir>`; see its docstring. On an Apple CPU, A2 takes about 6 minutes,
A5b about 2.5 minutes, A5a/A6 about 1 minute, and A1, A3 and A4 a few seconds each.

## Design notes

- **Seeds.** A2, A3 and A4 use their own seed bases (60000, 70000, 80000), so they never reuse E1 or sweep probes.
- **A2 settings** (factor 2 for the init loss, 300 Adam steps and a 50% drop for overfitting) were set on the
  correct variants only; alarms on correct variants are reported as false alarms.
- **A4** uses the same access as M: the candidate's outputs and the specification. The VAE fit is
  g = a ∇R + b ∇K over the active parameters; the DDPM fit is on the gradient with respect to the network
  output, in the basis {prediction, ε, x₀, 1}. The expected coefficient patterns are derived by hand from the
  catalog definitions and stated in the docstring.
- **A3** builds weak mutants from the catalog's own forward pass, so only the objective changes. The VAE
  `recon_weight` mutant is β-independent and is expected to be invisible to C1 (Proposition 1c), as
  `target_bias` is for the DDPM rule (Proposition 2).
- **A6** reports Fréchet distance in the 128-dimensional feature space of a trained MNIST classifier. Use
  “MNIST classifier-feature FD” for these within-study comparisons.
- **A5b** continues training with the same Adam state after the fix. Every arm gets 5,000 corrected steps, so
  later fixes also train for more steps in total.
