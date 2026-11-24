# DDPM separation with optimizer-matched controls

Each trajectory is paired with the correct run of the same seed and optimizer. The comparison uses the
100-step trailing mean of the declared noise-prediction MSE on each training minibatch. At each step, the
threshold equals twice the largest pairwise difference among the three smoothed correct runs for that
optimizer. **Onset** gives the first step of a 200-step window above threshold. A monitor can confirm
this window at onset + 199. The table uses the recorded [27 training trajectories](../results/e3d/e3d_01/traces).

| Training objective | Optimizer | Onset at seeds 17 / 29 / 43 | Earliest confirmation at those seeds |
|---|---|---|---|
| Correct | Adam | Reference | — |
| Target replaced with x₀ | Adam | 3 / 3 / 2 | 202 / 202 / 201 |
| Sum reduction | Adam | None during 10,000 steps | — |
| Target bias +0.1 | Adam | 217 / 341 / 184 | 416 / 540 / 383 |
| Detached prediction | Adam | 3 / 3 / 4 | 202 / 202 / 203 |
| Correct | SGD | Reference | — |
| Sum reduction | SGD | Training stopped at step 4 in all seeds | Window too short |
| Target bias +0.01 | Adam | None during 10,000 steps | — |
| Target bias +0.03 | Adam | None during 10,000 steps | — |

The saved historical report used Adam controls for every row. This table uses the SGD controls for the
two SGD rows. Sample quality and own-loss monitor results come from the same runs.

Run the following from the repository root to regenerate the full corrected summary in a separate directory.

```bash
python phase2/e3/summarize_e3d.py phase2/results/e3d/e3d_01 --out .local/e3d-summary
```
