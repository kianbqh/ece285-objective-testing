# Candidate 2 — completed week-one local GPU pilot

Report: `G:/CodexData/2026-10-15/new-chat-3/outputs/candidate2_week1_results_2026-10-21.md`.

This directory contains a completed feasibility experiment, not a production
verifier or a main-conference result. Controlled and natural examples are kept
separate. The two frozen contracts detect 4/8 planted error types; direct
mathematical unit tests detect 8/8. No observed false positives on the eight
designed correct variants. Seeds are repeated probes, not additional bugs.

## Reuse the existing environment

PowerShell, from this directory:

```powershell
& '.\.venv\Scripts\python.exe' '.\environment_witness.py'
```

The isolated environment uses G:/Python3.10 as its base. The CUDA packages are
local overrides; existing CPU packages were not replaced globally. For a clean
environment on another machine inspect env-spec.json and setup_environment.ps1.
The environment is intentionally not advertised as portable without its base.

## Run a new controlled experiment

```powershell
& '.\.venv\Scripts\python.exe' '.\runner.py' --mode all --run-id YOUR_NEW_UNIQUE_ID
```

Use a new ID; the runner rejects an existing output directory. This executes
96 checks plus 200 steps for each correct primary model. MNIST and the CIFAR
pilot are already available; no download is needed. Read the preregistration
and its engineering amendment before comparing runs. Numerical gradcheck uses
eight dense parameter directions, not the full coordinate Jacobian.

## External integration check

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& '.\.venv\Scripts\python.exe' '.\external_vae_check.py' --device cuda --dtype float64 --batch-size 2 --seed 285 --atol 1e-7 --rtol 1e-5 --output '.\results\YOUR_NEW_EXTERNAL_RESULT.json'
```

Preserve the initial and deterministic GPU result files. The original external
code is unchanged. This is one correct-model adaptation demo, not a defect
benchmark and not a human-cost measurement.

## Recorded coder pilot

`results/coder_pilot` contains exactly four original requests and responses,
their locked model/generation settings, two evaluation fixtures per request,
and completion markers. `coder_pilot.py` generates only; it never executes
model outputs. `evaluate_coder.py` executed only the inspected loss functions
after narrow AST validation. That validation is not a general security sandbox.
The scripts deliberately refuse to overwrite the existing pilot; a new pilot
must use a separate output path and preserve this evidence.

One request is correct, one gives a finite but wrong VAE loss, one produces
nonfinite values, and one throws a shape error at B=4. B=1 hides the latter.
Do not count runtime errors as successful semantic-contract detections.

## Evidence map

- `results/environment.json`: CUDA witness and versions.
- `results/controlled_20261021/controlled.jsonl`: every controlled probe.
- Same directory `controlled_summary.json`, `controlled.csv`, `training.json`,
  model checkpoints, `run_manifest.json`, `COMPLETED.json`.
- `results/external_vae_gpu_initial.json`: preserved failed execution-settings
  check. `external_vae_gpu_deterministic.json`: corrected execution settings.
- `results/coder_pilot/`: unedited generation and evaluation evidence.
- `notes/final_controlled_audit.md`: read-only result aggregation/review.
- `notes/coder_source_review.md`: source-only review before detector results.
- `sources/external_vae/manifest.json`: original repository provenance/hashes.
- `results/cifar_mirror.json`, `results/model_inventory.json`: fixed downloads.

All caches, data, temporary files and the environment are in this G: directory.
There is no paid API, remote training job, or ongoing scheduled experiment.
