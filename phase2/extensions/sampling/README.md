# Paired DDIM sampling interventions

This extension uses the archived MNIST diffusion weights and feature classifier from [E3](../../results/e3d/e3d_01). The [study protocol](../PROTOCOL.md) specifies the paired conditions. See the [results](../../results/extensions/sampling/report.md) for per-seed data, the matched sample strips and a replay audit.

## Reproduce

Use the project PyTorch environment and its cached MNIST data. From the repository root, choose a fresh output directory and run the commands below. Use the same output directory on each line.

```sh
python phase2/extensions/sampling/run_sampling.py --stage known --out .local/reproduction/sampling
python phase2/extensions/sampling/run_sampling.py --stage teacher --out .local/reproduction/sampling
python phase2/extensions/sampling/run_sampling.py --stage diagnosed --estimates phase2/results/extensions/challenge/sampling_estimates.json --out .local/reproduction/sampling
python phase2/extensions/sampling/replay_sampling.py --out .local/reproduction/sampling
python phase2/extensions/sampling/summarize_sampling.py --out .local/reproduction/sampling
```

Use `--device cpu` on each sampling or replay command for CPU execution. Numerical results and digests can depend on the device and library versions. The integrity check replays results on their original environment. Set `--data-root` on the sampling runner when MNIST lives outside the project default. Independent output directories allow separate experiments. Within one directory, run each stage serially; interrupted runs skip completed conditions with matching provenance.

## Outputs

- `rows/` contains 33 completed conditions. Three clean controls are shared by the two doses and six brightness controls reuse the corresponding biased samples. The other 27 rows correspond to independent 10,000-image samplings. The estimated-offset and known-offset calls execute separately.
- `teacher/` contains six dose–seed pairs, each evaluated on 1,000 fixed validation images at three timesteps. The formal subset is separate from the earlier 64-image exploratory subset.
- `paired.csv` includes the clean controls under each dose for direct comparisons. The denominator of the recovery fraction is the within-seed FD increase from clean to biased. `teacher.csv` contains all 18 teacher-forced measurements.
- `images/` stores the first 16 generated images using the same noise draws and one shared [0,1] display scale. The JSON records also include a digest of the first 64 float32 images for replay.
- `manifest.json` identifies the classifier, sampler, network weights and environment. Each estimated-offset row records the SHA-256 of the frozen handoff JSON. `replay.json` checks the first 64 outputs of two freshly generated batches and compares the known and diagnosed corrections.
