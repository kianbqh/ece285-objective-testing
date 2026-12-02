# Three loss queries, paired diffusion sampling and objective repair

The [protocol](PROTOCOL.md) fixes the primary +0.01 dose, +0.03 replication, three training seeds, six code-writing specifications, and the comparison budgets. The [separate controlled repair protocol](repair/supplement_protocol.md) records the addition of six runnable starting programs after seeing poor public feedback availability in the natural cohort.

## Reproduce the loss-to-sampling handoff

The [fixed estimator](diagnostic/estimator.py) queries a scalar callback at three controlled predictions. The [independent challenge](challenge/loss_challenge.py) presents ten anonymous callbacks across six seeds, including the three training objectives from the archived MNIST runs. The sampling pipeline uses the median of each dose's six estimates at full precision. The [observations](../results/extensions/challenge/anonymous_results.csv), [answer key and summary](../results/extensions/challenge/revealed.json), and [sampling handoff](../results/extensions/challenge/sampling_estimates.json) can be inspected without starting PyTorch. For a fresh CPU run, use a new directory:

```sh
python phase2/extensions/challenge/loss_challenge.py --out .local/reproduction/new-scalar-challenge
```

The [external diagnostic guide](diagnostic/README.md) gives the commands for the pinned lucidrains comparison. For the paired sampler use the [sampling instructions](sampling/README.md), the checkpoints already tracked in the repository, and the MNIST cache prepared for the project. The clean and brightness-matched controls are paired with the corresponding training seed on the same device.

### Earlier RTX 3080 pilot

The [original pilot measurements](../results/extensions/pilot/bias_pilot.json) compare two frozen models on 64 MNIST validation digits at three timesteps and three training seeds. For training seed 17, the pilot also measured the mean brightness of 128 generated images per condition using the known offset of 0.01. Run `python phase2/extensions/bias_pilot.py` from a CUDA environment with the project’s MNIST cache to print the same measurements. The [separate timing run](../results/extensions/pilot/rtx3080_timing.json) records one clean 10,000-image, 100-step DDIM evaluation. The [formal paired experiment](../results/extensions/sampling/report.md) reports sample quality across all three training seeds.

## Reproduce the repair comparison

The [repair instructions](repair/README.md) describe the public prompts, model revision, limited tensor-expression interface, and three matched feedback conditions. A separate implementation calculates the [held-out losses and gradients](challenge/hidden_repair.py); it uses four reproducible geometries per program. The frozen natural and controlled replies are scored separately. The optional single-fence sensitivity extracts the contents of one unambiguous Python fence even if surrounded by prose; it keeps the code and original feedback unchanged.

One controlled reply contained both a displayed formula and a Python implementation. After observing it, we applied a second retrospective policy uniformly to all 72 archived texts. It selects a single syntactically complete fenced block defining `objective`, without using any test outcomes to choose the block. Use `--unique-function` in place of `--single-fence` to reproduce it.

Arm B supplies two numeric discrepancies on the public fixture, one for the loss value and one for the combined gradient. Arm C adds per-example gradient scales and a residual for each active tensor group. The reference implementation available to the hidden grader is independent of the public one. Six positive references, six valid programs in the permitted tensor language, and twelve negative controls span the four hidden geometries. Separate assistant roles prepared the fixtures and generation pipeline. The experiment uses the local model that produced the pilot replies.

A [second grading implementation](challenge/independent_repair_check.py) independently derived analytical gradients and tested four additional geometries per program. It reproduced the strict and unique-function results for all 72 submitted texts. [Independent grading record](../results/extensions/challenge/independent_repair_check.json)

```sh
python phase2/extensions/challenge/grade_submissions.py --self-check
python phase2/extensions/challenge/grade_submissions.py --out .local/natural-grades.json
python phase2/extensions/challenge/grade_submissions.py --single-fence --out .local/natural-fence-grades.json
python phase2/extensions/challenge/grade_submissions.py --cohort controlled --out .local/controlled-grades.json
python phase2/extensions/challenge/grade_submissions.py --cohort controlled --single-fence --out .local/controlled-fence-grades.json
```

## Verify the archived experiment

```sh
python phase2/extensions/audit_extensions.py
```

The audit uses only the Python standard library. It recomputes signed offsets from the three recorded scalar losses, checks the sampling handoff, hashes source files, weights and image grids, recomputes paired FD recovery, and reconciles model responses with their held-out scores and shared feedback. To rerun the original [external objective tests](../e2/README.md), follow their separate reproduction guide.
