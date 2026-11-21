# E3 report: e3_cpu_01

Seeds [17, 29, 43]; same initial parameters per seed: {'17': True, '29': True, '43': True}; runs stopped by a non-finite loss: none.

## Test set (10,000 images, evaluated once after training)

Final step. Each cell is the range over seeds. R uses three fixed posterior draws; K is analytic.

| Version | R | K | R + 0.7K | Active units | ‖mean code‖ | Aggregate var. | Posterior std | KL(q(z) ‖ prior) |
|---|---|---|---|---|---|---|---|---|
| correct  R + 0.7K | 107.3 to 108.4 | 16.1 to 16.5 | 118.8 to 119.9 | 8 | 0.409 to 0.426 | 1.34 to 1.35 | 0.157 to 0.164 | 0.293 to 0.316 |
| beta_all  0.7(R + K) | 108.9 to 109.6 | 14.3 to 14.8 | 119.2 to 119.7 | 8 | 0.3 to 0.339 | 1.21 to 1.24 | 0.181 to 0.194 | 0.149 to 0.159 |
| kl_omitted  R | 107.8 to 109.2 | 266.5 to 277.1 | 295.7 to 301.8 | 8 | 12.5 to 14.5 | 27.5 to 30.8 | 9.6e-04 to 0.00219 | 176.0 to 198.4 |
| kl_sign  R − 0.7K | 220.2 to 2.3e+12 | 3.7e+11 to 5.5e+26 | 2.6e+11 to 3.9e+26 | 8 | 4483.7 to 8.2e+05 | 8.9e+09 to 1.4e+26 | 0 to 1.0e+11 | 3.7e+11 to 5.5e+26 |
| detach_recon  sg(R) + 0.7K | 545.6 to 548.2 | 1.7e-06 to 2.7e-06 | 545.6 to 548.2 | 0 | 8.1e-04 to 0.00128 | 1 | 1 | 6.7e-07 to 1.1e-06 |
| sweep_b0 | 107.8 to 109.2 | 266.5 to 277.1 | 295.7 to 301.8 | 8 | 12.5 to 14.5 | 27.5 to 30.8 | 9.6e-04 to 0.00219 | 176.0 to 198.4 |
| sweep_b0.1 | 105.8 to 107.9 | 30.3 to 30.6 | 127.2 to 129.1 | 8 | 1.83 to 1.94 | 2.89 to 3.16 | 0.077 to 0.0823 | 5.26 to 5.82 |
| sweep_b0.3 | 107.2 to 107.6 | 20.9 to 21.4 | 122.0 to 122.3 | 8 | 0.94 to 0.95 | 1.75 to 1.79 | 0.109 to 0.118 | 1.26 to 1.34 |
| sweep_b1 | 108.9 to 109.6 | 14.3 to 14.8 | 119.2 to 119.7 | 8 | 0.3 to 0.339 | 1.21 to 1.24 | 0.181 to 0.194 | 0.149 to 0.159 |
| sweep_b2 | 114.8 to 115.2 | 11.1 to 11.2 | 122.6 to 122.9 | 8 | 0.201 to 0.27 | 1.11 to 1.13 | 0.271 to 0.279 | 0.0535 to 0.0764 |
| sweep_b4 | 125.7 to 126.5 | 7.5 to 7.57 | 131.0 to 131.7 | 8 | 0.126 to 0.226 | 1.05 to 1.07 | 0.415 to 0.428 | 0.0189 to 0.0386 |

## Symptom matrix: what monitoring would have shown

Each cell lists, per seed, the first training step at which the signal fires.

- **Non-finite loss, upward trend, spike** read only that run's own training loss. Trend: the 100-step mean is more than 2% above its value 500 steps earlier. Spike: a loss more than 6 standard deviations above the previous 200 steps. Alarms on the correct row are false alarms.
- **R separates, K separates** compare the minibatch term with the correct run of the same seed: the first step from which the gap stays above 2× the spread between correct runs for 200 steps. This needs a correct implementation to compare with.
- **Δ at the end** is the incorrect model minus the correct model of the same seed on the test set.

| Version | Non-finite loss | Upward trend | Spike | R separates | K separates | Δ(R + 0.7K) at the end | Δ KL(q(z) ‖ prior) at the end |
|---|---|---|---|---|---|---|---|
| correct  R + 0.7K | never | never | never | reference | reference | reference | reference |
| beta_all  0.7(R + K) | never | never | never | 977, 963, 961 | 34, 34, 35 | -0.293 to 0.461 | -0.157 to -0.138 |
| kl_omitted  R | never | never | never | never | 31, 28, 31 | 176.5 to 182.9 | 175.7 to 198.1 |
| kl_sign  R − 0.7K | never | 701, 713, never | 2702, 816, never | 48, 34, 108 | 29, 24, 29 | 2.6e+11 to 3.9e+26 | 3.7e+11 to 5.5e+26 |
| detach_recon  sg(R) + 0.7K | never | never | never | 7, 7, 8 | 19, 3, 16 | 425.7 to 429.3 | -0.316 to -0.293 |

## Validation set (5,000 images)

| Version | R | K | R + 0.7K | Active units | ‖mean code‖ | Aggregate var. | Posterior std | KL(q(z) ‖ prior) |
|---|---|---|---|---|---|---|---|---|
| correct  R + 0.7K | 108.3 to 109.5 | 16.0 to 16.3 | 119.7 to 120.9 | 8 | 0.335 to 0.353 | 1.32 to 1.34 | 0.157 to 0.164 | 0.256 to 0.29 |
| beta_all  0.7(R + K) | 109.8 to 110.4 | 14.3 to 14.7 | 120.0 to 120.6 | 8 | 0.243 to 0.262 | 1.2 to 1.23 | 0.182 to 0.194 | 0.124 to 0.141 |
| kl_omitted  R | 108.6 to 109.9 | 261.1 to 270.9 | 292.6 to 298.2 | 8 | 12.2 to 14.2 | 27.2 to 30.8 | 9.9e-04 to 0.00222 | 172.2 to 193.3 |
| kl_sign  R − 0.7K | 220.1 to 2.0e+12 | 3.6e+11 to 1.3e+27 | 2.5e+11 to 8.9e+26 | 8 | 4426.6 to 8.1e+05 | 8.4e+09 to 3.2e+26 | 0 to 1.4e+11 | 3.6e+11 to 1.3e+27 |
| detach_recon  sg(R) + 0.7K | 545.6 to 548.1 | 1.8e-06 to 2.6e-06 | 545.6 to 548.1 | 0 | 8.1e-04 to 0.00128 | 1 | 1 | 6.7e-07 to 1.1e-06 |
| sweep_b0 | 108.6 to 109.9 | 261.1 to 270.9 | 292.6 to 298.2 | 8 | 12.2 to 14.2 | 27.2 to 30.8 | 9.9e-04 to 0.00222 | 172.2 to 193.3 |
| sweep_b0.1 | 106.7 to 108.6 | 30.0 to 30.4 | 127.9 to 129.6 | 8 | 1.77 to 1.88 | 2.87 to 3.12 | 0.0776 to 0.0824 | 5.09 to 5.63 |
| sweep_b0.3 | 108.1 to 108.4 | 20.8 to 21.3 | 123.0 | 8 | 0.886 to 0.899 | 1.72 to 1.76 | 0.109 to 0.117 | 1.19 to 1.24 |
| sweep_b1 | 109.8 to 110.4 | 14.3 to 14.7 | 120.0 to 120.6 | 8 | 0.243 to 0.262 | 1.2 to 1.23 | 0.182 to 0.194 | 0.124 to 0.141 |
| sweep_b2 | 115.6 to 116.0 | 11.0 to 11.1 | 123.3 to 123.8 | 8 | 0.152 to 0.179 | 1.1 to 1.12 | 0.271 to 0.279 | 0.0451 to 0.0546 |
| sweep_b4 | 126.5 to 127.4 | 7.44 to 7.52 | 131.7 to 132.6 | 8 | 0.115 to 0.161 | 1.04 to 1.06 | 0.415 to 0.429 | 0.0177 to 0.0238 |

## Figures

- `e3_curves.png`: R, K, R + 0.7K and the aggregate-posterior KL on 512 validation images every 500 steps.
- `e3_prior_samples.png`: 64 fixed z ~ N(0, I) per model; one row per version, one column per seed.
- `e3_reconstructions.png`: 32 fixed test images (top half) and their reconstructions at z = μ.
- `e3_rate_distortion.png`: test R against K for the correct loss at each β and for each error.
