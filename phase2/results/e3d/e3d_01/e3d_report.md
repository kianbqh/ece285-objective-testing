# E3-D report: e3d_01

Small U-Net DDPM on MNIST, seeds [17, 29, 43]. FID: small-classifier features (as in A6), 10,000 DDIM samples (100 steps) from the EMA model against the 10,000 test images. Validation eps-MSE: declared objective on 1,000 held-out images at fixed noise and timesteps, EMA model, last evaluation. Sample mean: average pixel value in [0, 1] (MNIST test mean is about 0.13).

## End state

| Version | Runs | FID | Validation eps-MSE | Sample mean | Stopped early | Train minutes |
|---|---|---|---|---|---|---|
| correct (Adam) | 3 | 20.81 to 26.15 | 0.0210 to 0.0211 | 0.163 to 0.165 | none | 6.3 to 6.5 |
| target_x0 | 3 | 1213.52 to 1272.34 | 1.7240 to 1.7244 | 0.432 to 0.469 | none | 6.4 to 6.8 |
| reduction_sum | 3 | 20.80 to 26.14 | 0.0210 to 0.0211 | 0.163 to 0.165 | none | 6.3 to 6.6 |
| target_bias (+0.1) | 3 | 721.82 to 837.18 | 0.0310 to 0.0311 | 0.459 to 0.534 | none | 6.0 to 6.2 |
| detach_pred | 3 | 677.21 to 799.07 | 1.0303 to 1.1098 | 0.489 to 0.523 | none | 6.2 to 6.7 |
| correct (SGD) | 3 | 128.00 to 145.32 | 0.0253 to 0.0259 | 0.186 to 0.199 | none | 6.2 to 6.5 |
| reduction_sum (SGD) | 3 | n/a | n/a | 0.500 | step 4: non-finite loss; step 4: non-finite loss; step 4: non-finite loss | 0.0 |
| target bias +0.01 | 3 | 51.80 to 64.81 | 0.0211 to 0.0212 | 0.188 to 0.191 | none | 6.4 to 6.6 |
| target bias +0.03 | 3 | 189.64 to 225.37 | 0.0219 to 0.0220 | 0.284 to 0.321 | none | 6.2 to 6.3 |

## Symptom matrix: what monitoring would have shown

First step at which each signal fires, per seed. Monitors on the own training loss: non-finite, upward trend (100-step mean 2% above its value 500 steps earlier), spike (6 standard deviations above the previous 200 steps), no progress (100-step mean at step 2,000 above 95% of the first 100 steps). Declared objective separates: the plain eps-MSE on the same minibatch stays further from the correct run than 2x the spread between correct runs, for 200 steps (needs a correct implementation).

| Version | Non-finite | Upward trend | Spike | No progress | Declared objective separates |
|---|---|---|---|---|---|
| correct (Adam) | never | 4734, 5504, 4173 | never | never | reference |
| target_x0 | never | 2786, 2258, 5111 | never | never | 3, 3, 2 |
| reduction_sum | never | 4734, 5504, 4173 | never | never | never |
| target_bias (+0.1) | never | 4732, 5504, 4172 | never | never | 217, 341, 184 |
| detach_pred | never | never | never | 2000, 2000, 2000 | 3, 3, 4 |
| correct (SGD) | never | 4734, 5504, 4172 | never | never | 189, 183, 183 |
| reduction_sum (SGD) | 4, 4, 4 | never | never | never | never |
| target bias +0.01 | never | 4734, 5509, 4173 | never | never | never |
| target bias +0.03 | never | 4733, 5713, 4173 | never | never | never |

## Figures

- `e3d_curves.png`: own training loss and the declared eps-MSE (100-step means) for every run.
- `e3d_samples.png`: 64 DDIM samples per run; one row per version, one column per seed.
