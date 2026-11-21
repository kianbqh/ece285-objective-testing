# A5b: catching the KL-omitted error at step k

Seeds [17, 29, 43]. Each run trains on R for k steps, then on R + 0.7K for 5000 steps with the same Adam state. Gaps are the test metric minus the k = 0 (correct) run of the same seed, averaged over seeds. Recovery is the number of corrected steps until the declared objective on the 5,000 validation images is within 1% of the k = 0 run's final value (evaluated every 250 steps). Extra steps = k + mean recovery − mean recovery at k = 0: the training a late fix costs compared with catching the error before the first step.

| k (steps before the fix) | Δ R + 0.7K | Δ R | Δ K | Δ KL(q(z) ‖ prior) | Recovery (corrected steps, per seed) | Extra steps |
|---|---|---|---|---|---|---|
| 0 | +0.00 | +0.00 | +0.00 | +0.000 | 4500, 4500, 4500 | 0 |
| 500 | +1.02 | +1.06 | -0.07 | +0.012 | never, 4500, 5000 | - |
| 1000 | +1.67 | +1.66 | +0.01 | +0.023 | never, never, never | - |
| 2500 | +0.84 | +0.60 | +0.34 | +0.037 | 5000, 4250, 5000 | 2750 |
| 5000 | -0.39 | -0.70 | +0.44 | +0.057 | 4000, 3000, 3500 | 4000 |

- `a5b_fix_at_k.png`: declared objective and aggregate-posterior KL against steps since the fix.
