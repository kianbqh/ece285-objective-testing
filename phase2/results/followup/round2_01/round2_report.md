# Follow-up round 2: round2_01

Commit 9f7d6cdde877eb2827284943d2e89e9a0bb34516, finished Fri Nov 13 20:18:30 PST 2026.

## E3 report: e3_convb_cpu_01

Seeds [17, 29, 43]; same initial parameters per seed: {'17': True, '29': True, '43': True}; runs stopped by a non-finite loss: none.

### Test set (10,000 images, evaluated once after training)

Final step. Each cell is the range over seeds. R uses three fixed posterior draws; K is analytic.

| Version | R | K | R + 0.7K | Active units | ‖mean code‖ | Aggregate var. | Posterior std | KL(q(z) ‖ prior) |
|---|---|---|---|---|---|---|---|---|
| correct  R + 0.7K | 92.9 to 93.8 | 17.7 to 18.0 | 105.5 to 106.2 | 8 | 0.184 to 0.23 | 0.965 to 1.01 | 0.11 to 0.115 | 0.0226 to 0.0363 |
| beta_all  0.7(R + K) | 94.9 to 96.1 | 15.9 to 16.1 | 106.1 to 107.3 | 8 | 0.128 to 0.176 | 0.954 to 1 | 0.141 to 0.143 | 0.016 to 0.0262 |
| kl_omitted  R | 90.7 to 206.1 | 60.8 to 85.1 | 133.3 to 265.6 | 0 to 8 | 2.57 to 12.6 | 0.0399 to 1.06 | 0.00122 to 0.331 | 3.66 to 85.1 |
| kl_sign  R − 0.7K | 206.0 to 206.4 | 6.1e+20 to 2.2e+21 | 4.3e+20 to 1.6e+21 | 0 | 1254.8 to 1255.4 | 1.5e+20 to 5.6e+20 | 4.4e+09 to 1.7e+10 | 6.1e+20 to 2.2e+21 |
| detach_recon  sg(R) + 0.7K | 515.2 to 582.9 | 5.2e-07 to 6.4e-06 | 515.2 to 582.9 | 0 | 4.8e-04 to 0.00288 | 1 | 1 | 2.1e-07 to 5.9e-06 |
| sweep_b0 | 90.7 to 206.1 | 60.8 to 85.1 | 133.3 to 265.6 | 0 to 8 | 2.57 to 12.6 | 0.0399 to 1.06 | 0.00122 to 0.331 | 3.66 to 85.1 |
| sweep_b0.1 | 89.7 to 91.7 | 26.7 to 27.4 | 108.9 to 110.3 | 8 | 0.542 to 0.894 | 0.833 to 0.867 | 0.0328 to 0.0353 | 0.365 to 0.51 |
| sweep_b0.3 | 91.4 to 92.3 | 21.7 to 22.0 | 106.7 to 107.5 | 8 | 0.286 to 0.517 | 0.906 to 0.94 | 0.0655 to 0.0682 | 0.108 to 0.173 |
| sweep_b1 | 94.9 to 96.1 | 15.9 to 16.1 | 106.1 to 107.3 | 8 | 0.127 to 0.176 | 0.951 to 1 | 0.141 to 0.144 | 0.0157 to 0.0255 |
| sweep_b2 | 100.3 to 101.7 | 12.4 to 12.5 | 109.1 to 110.4 | 8 | 0.108 to 0.251 | 0.989 to 1.01 | 0.23 to 0.232 | 0.008 to 0.0363 |
| sweep_b4 | 113.1 to 114.3 | 8.42 to 8.66 | 119.2 to 120.2 | 8 | 0.133 to 0.162 | 0.981 to 1.02 | 0.374 to 0.387 | 0.012 to 0.0163 |

### Symptom matrix: what monitoring would have shown

Each cell lists, per seed, the first training step at which the signal fires.

- **Non-finite loss, upward trend, spike** read only that run's own training loss. Trend: the 100-step mean is more than 2% above its value 500 steps earlier. Spike: a loss more than 6 standard deviations above the previous 200 steps. Alarms on the correct row are false alarms.
- **R separates, K separates** compare the minibatch term with the correct run of the same seed: the first step from which the gap stays above 2× the spread between correct runs for 200 steps. This needs a correct implementation to compare with.
- **Δ at the end** is the incorrect model minus the correct model of the same seed on the test set.

| Version | Non-finite loss | Upward trend | Spike | R separates | K separates | Δ(R + 0.7K) at the end | Δ KL(q(z) ‖ prior) at the end |
|---|---|---|---|---|---|---|---|
| correct  R + 0.7K | never | never | never | reference | reference | reference | reference |
| beta_all  0.7(R + K) | never | never | never | never, 1811, never | 914, 856, 861 | 0.278 to 1.06 | -0.0155 to -0.00654 |
| kl_omitted  R | never | never | never | 587, 491, 420 | 9, 3, 3 | 27.7 to 159.4 | 3.63 to 85.1 |
| kl_sign  R − 0.7K | never | never | 1028, never, never | 532, 482, 133 | 2, 2, 2 | 4.3e+20 to 1.6e+21 | 6.1e+20 to 2.2e+21 |
| detach_recon  sg(R) + 0.7K | never | never | never | 51, 53, 56 | 3, 14, 14 | 409.1 to 476.7 | -0.0363 to -0.0226 |

### Validation set (5,000 images)

| Version | R | K | R + 0.7K | Active units | ‖mean code‖ | Aggregate var. | Posterior std | KL(q(z) ‖ prior) |
|---|---|---|---|---|---|---|---|---|
| correct  R + 0.7K | 93.7 to 94.6 | 17.7 to 18.0 | 106.3 to 107.0 | 8 | 0.176 to 0.224 | 0.986 to 1.03 | 0.111 to 0.116 | 0.0284 to 0.0352 |
| beta_all  0.7(R + K) | 95.7 to 97.0 | 15.9 to 16.1 | 106.9 to 108.1 | 8 | 0.125 to 0.142 | 0.977 to 1.02 | 0.143 to 0.145 | 0.0155 to 0.0254 |
| kl_omitted  R | 91.5 to 206.1 | 60.5 to 85.1 | 133.8 to 265.7 | 0 to 8 | 2.53 to 12.6 | 0.0399 to 1.08 | 0.00125 to 0.331 | 3.55 to 85.1 |
| kl_sign  R − 0.7K | 206.1 to 206.5 | 6.1e+20 to 2.2e+21 | 4.3e+20 to 1.6e+21 | 0 | 1254.8 to 1255.4 | 1.5e+20 to 5.6e+20 | 4.4e+09 to 1.7e+10 | 6.1e+20 to 2.2e+21 |
| detach_recon  sg(R) + 0.7K | 515.1 to 583.1 | 5.4e-07 to 6.5e-06 | 515.1 to 583.1 | 0 | 4.9e-04 to 0.00291 | 1 | 1 | 2.1e-07 to 6.1e-06 |
| sweep_b0 | 91.5 to 206.1 | 60.5 to 85.1 | 133.8 to 265.7 | 0 to 8 | 2.53 to 12.6 | 0.0399 to 1.08 | 0.00125 to 0.331 | 3.55 to 85.1 |
| sweep_b0.1 | 90.5 to 92.5 | 26.6 to 27.4 | 109.7 to 111.1 | 8 | 0.538 to 0.892 | 0.851 to 0.887 | 0.0335 to 0.0358 | 0.346 to 0.502 |
| sweep_b0.3 | 92.2 to 93.0 | 21.7 to 22.0 | 107.5 to 108.2 | 8 | 0.284 to 0.508 | 0.922 to 0.965 | 0.0663 to 0.0689 | 0.097 to 0.17 |
| sweep_b1 | 95.7 to 97.0 | 15.9 to 16.1 | 106.9 to 108.1 | 8 | 0.122 to 0.142 | 0.973 to 1.02 | 0.143 to 0.145 | 0.0155 to 0.0245 |
| sweep_b2 | 101.1 to 102.4 | 12.4 to 12.5 | 109.8 to 111.1 | 8 | 0.0855 to 0.197 | 1.01 to 1.02 | 0.232 to 0.234 | 0.0098 to 0.0276 |
| sweep_b4 | 113.7 to 115.0 | 8.38 to 8.63 | 119.7 to 120.8 | 8 | 0.11 to 0.145 | 0.993 to 1.03 | 0.377 to 0.39 | 0.0126 to 0.0136 |

### Figures

- `e3_curves.png`: R, K, R + 0.7K and the aggregate-posterior KL on 512 validation images every 500 steps.
- `e3_prior_samples.png`: 64 fixed z ~ N(0, I) per model; one row per version, one column per seed.
- `e3_reconstructions.png`: 32 fixed test images (top half) and their reconstructions at z = μ.
- `e3_rate_distortion.png`: test R against K for the correct loss at each β and for each error.

## A5a + A6: sample quality from the prior and from a fitted Gaussian mixture

Feature classifier: small CNN trained 2 epochs on the E3 training split; validation accuracy 0.9816, test accuracy 0.9839. FID on its 128-d features, 10000 samples against the 10,000 test images (lower is better). Real training images score 1.31. Ranges are over seeds [17, 29, 43].

| Model | FID, samples from N(0, I) | FID, samples from a 10-component GMM on the codes |
|---|---|---|
| `canonical` | 125.45 to 129.21 | 65.89 to 67.18 |
| `beta_all` | 117.14 to 126.81 | 67.42 to 68.49 |
| `kl_omitted` | 473.14 to 1241.72 | 62.44 to 1147.15 |
| `kl_sign` | 1142.32 to 1198.19 | n/a |
| `detach_recon` | 1236.94 to 1269.79 | 1241.85 to 1275.26 |
| `sweep_b0` | 473.14 to 1241.72 | 62.44 to 1147.15 |
| `sweep_b0.1` | 154.45 to 196.68 | 53.12 to 65.19 |
| `sweep_b0.3` | 143.52 to 151.73 | 59.97 to 63.34 |
| `sweep_b1` | 116.03 to 127.61 | 67.56 to 69.82 |
| `sweep_b2` | 130.52 to 134.59 | 82.53 to 86.69 |
| `sweep_b4` | 168.97 to 178.64 | 113.43 to 132.49 |

- `a5_prior_samples.png`, `a5_gmm_samples.png`: 64 samples per model; rows canonical, beta_all, kl_omitted, kl_sign, detach_recon; columns seeds.

## R1: real VAE loss bugs from public examples

MLP VAE A, latent size d = 8, 10 probes per version, float64, E1 tolerances. Declared objective: per-image R + K (beta = 1), batch mean. Cells count probes on which each check fails (flags the version). The diagnosis fits the gradient as a grad R + b grad K.

| Version (source) | Predicted | S-finite | M | C0 | Enc. | C1 | a | b | Diagnosis | Fit residual |
|---|---|---|---|---|---|---|---|---|---|---|
| [`examples_pre296`](https://github.com/pytorch/examples/pull/296) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 0.001276 | 0.001276 | whole loss scaled by 0.001276 | 2e-15 |
| [`examples_issue290`](https://github.com/pytorch/examples/issues/290) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 0.001276 | 0.125 | R weight 0.001276, KL weight 0.125: effective beta 98 (declared 1) | 3e-15 |
| [`examples_current`](https://github.com/pytorch/examples/blob/main/vae/main.py) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 4 | 4 | whole loss scaled by 4 | 1e-15 |
| [`keras_issue270`](https://github.com/keras-team/keras-io/issues/270) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 1 | 0.125 | R weight 1, KL weight 0.125: effective beta 0.125 (declared 1) | 1e-15 |
| [`examples_issue298`](https://github.com/pytorch/examples/issues/298) | pass | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 1 | 1 | matches the declared objective | 1e-15 |

With d = 8 here (20 in the original example), the issue-290 formula gives an effective beta of 784/d = 98 (39.2 in the original), and the keras formula 1/d = 0.125 (1/2 in the keras example's 2-d latent space).

## C2: cost of each check

CPU (4 threads), median of 7 repeats after a warm-up (S-grad: fewer). Checks run on the E1 probe (batch 4, float64); a training step is one Adam step of the same model at batch 64 in float32.

| Family | Impl. | Check | ms | Training steps |
|---|---|---|---|---|
| vae | A | S-finite | 1.5 | 0.6 |
| vae | A | S-grad | 35.9 | 14.7 |
| vae | A | M | 2.9 | 1.2 |
| vae | A | Decoder rule | 2.3 | 1.0 |
| vae | A | Encoder rule | 2.9 | 1.2 |
| vae | A | C1 | 5.1 | 2.1 |
| vae | A | one training step (batch 64, float32) | 2.4 | 1 |
| vae | B | S-finite | 2.9 | 0.4 |
| vae | B | S-grad | 48.7 | 7.1 |
| vae | B | M | 5.1 | 0.7 |
| vae | B | Decoder rule | 4.6 | 0.7 |
| vae | B | Encoder rule | 5.8 | 0.8 |
| vae | B | C1 | 9.2 | 1.4 |
| vae | B | one training step (batch 64, float32) | 6.8 | 1 |
| ddpm | A | S-finite | 13.0 | 0.4 |
| ddpm | A | S-grad | 122.0 | 3.7 |
| ddpm | A | M | 21.4 | 0.7 |
| ddpm | A | Fixed-x_t rule | 34.4 | 1.1 |
| ddpm | A | C1 | 34.2 | 1.0 |
| ddpm | A | one training step (batch 64, float32) | 32.7 | 1 |
| ddpm | B | S-finite | 19.1 | 0.3 |
| ddpm | B | S-grad | 154.6 | 2.1 |
| ddpm | B | M | 29.4 | 0.4 |
| ddpm | B | Fixed-x_t rule | 43.7 | 0.6 |
| ddpm | B | C1 | 45.1 | 0.6 |
| ddpm | B | one training step (batch 64, float32) | 72.8 | 1 |

Median per-check time recorded in the E1 and sweep rows (CUDA, batch 4, float64, canonical variant, includes gradcheck setup):

| Family | Impl. | Check | ms |
|---|---|---|---|
| ddpm | A | Fixed-x_t rule | 41.4 |
| ddpm | A | M | 109.9 |
| ddpm | A | S-finite | 20.2 |
| ddpm | A | S-grad | 153.2 |
| ddpm | B | Fixed-x_t rule | 39.3 |
| ddpm | B | M | 76.6 |
| ddpm | B | S-finite | 17.0 |
| ddpm | B | S-grad | 171.5 |
| vae | A | Decoder rule | 9.6 |
| vae | A | Encoder rule | 17.7 |
| vae | A | M | 35.5 |
| vae | A | S-finite | 9.7 |
| vae | A | S-grad | 72.2 |
| vae | B | Decoder rule | 12.5 |
| vae | B | Encoder rule | 20.3 |
| vae | B | M | 52.2 |
| vae | B | S-finite | 12.1 |
| vae | B | S-grad | 101.6 |
