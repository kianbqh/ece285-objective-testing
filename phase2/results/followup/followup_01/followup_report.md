# Follow-up experiments: followup_01

Commit c0cca13a4c080a9992a24ecacfced9654f82e638, E3 run e3_cpu_01, finished Fri Nov 13 19:48:20 PST 2026.

## A1: check ablation and minimal suites

6496 probes (E1 plus sweep L1). A check catches a bug if it fails on every probe of that bug.

### Which checks catch each bug

| Bug | Probes | Caught by (every probe) | Caught on some probes |
|---|---|---|---|
| vae `beta_all` | 406 | M, C0, Enc., C1 | - |
| vae `kl_omitted` | 406 | M, Enc., C1 | - |
| vae `kl_sign` | 406 | M, Enc., C1 | - |
| vae `detach_recon` | 406 | S-grad, M | - |
| ddpm `target_x0` | 406 | M, C0, C1 | - |
| ddpm `reduction_sum` | 406 | M, C0, C1 | - |
| ddpm `target_bias` | 406 | M | - |
| ddpm `detach_pred` | 406 | S-finite, S-grad, M, C0, C1 | - |

### Each check alone

| Check | Bugs caught (of 8) | False alarms / correct probes |
|---|---|---|
| S-finite | 1 | 0/3248 |
| S-grad | 2 | 0/3248 |
| M | 8 | 0/3248 |
| C0 | 4 | 0/3248 |
| Enc. | 3 | 0/1218 |
| C1 | 6 | 0/3248 |

### Smallest suites with no false alarms

- With M: 8/8 bugs; smallest sets: {M}.
- Without M (gradient checks and relations only): 7/8 bugs; smallest sets: {S-grad, C1}. Missed by every reference-free check: ddpm target_bias.

## A2: generic step-0 unit tests on the catalog

320 probes (10 seeds x 2 implementations x 16 variants), float32. Cells count the probes on which the check fails. Settings: init loss within 2x of the uninformative value (VAE 543.4, DDPM 1); one Adam step at lr 0.001 must change every trainable tensor; 300 Adam steps on one fixed batch must cut the own loss by 50%. VAE losses are at the declared beta 0.7.

| Variant | Probes | Init loss | Params change | Overfit one batch |
|---|---|---|---|---|
| vae `canonical` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| vae `equivalent_reduction` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| vae `distribution_kl` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| vae `frozen_encoder` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| vae `beta_all` | 20 | 0/20 | 0/20 | 0/20 |
| vae `kl_omitted` | 20 | 0/20 | 0/20 | 0/20 |
| vae `kl_sign` | 20 | 0/20 | 0/20 | 0/20 |
| vae `detach_recon` | 20 | 0/20 | 20/20 | 20/20 |
| ddpm `canonical` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| ddpm `equivalent_reduction` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| ddpm `weighted_mse` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| ddpm `microbatch_equivalent` (correct) | 20 | 0/20 | 0/20 | 0/20 |
| ddpm `target_x0` | 20 | 19/20 | 0/20 | 0/20 |
| ddpm `reduction_sum` | 20 | 20/20 | 0/20 | 0/20 |
| ddpm `target_bias` | 20 | 0/20 | 0/20 | 0/20 |
| ddpm `detach_pred` | 20 | 0/20 | 20/20 | 20/20 |

### Totals

| Check | Bugs caught on every probe (of 8) | False alarms / correct probes |
|---|---|---|
| Init loss | 1 | 0/160 |
| Params change | 2 | 0/160 |
| Overfit one batch | 2 | 0/160 |

Bugs caught by at least one generic check on every probe: vae `detach_recon`, ddpm `reduction_sum`, ddpm `detach_pred`.

## A4: diagnosis from gradients at the probe point

320 probes (10 seeds x 2 implementations x 16 variants), float64, random init. Fit tolerance 1e-06 (relative residual); coefficient tolerance 0.0001.

### VAE: confusion matrix (rows: true variant, columns: diagnosis)

| True \ diagnosed | correct | beta_all | kl_omitted | kl_sign | detach_recon |
|---|---|---|---|---|---|
| correct | 80 | 0 | 0 | 0 | 0 |
| beta_all | 0 | 20 | 0 | 0 | 0 |
| kl_omitted | 0 | 0 | 20 | 0 | 0 |
| kl_sign | 0 | 0 | 0 | 20 | 0 |
| detach_recon | 0 | 0 | 0 | 0 | 20 |

Correctly labelled: 160/160.

Mean fitted coefficients and the diagnosis text for the first probe:

| Variant | a (R) | b (K) | Diagnosis | Max fit residual |
|---|---|---|---|---|
| `canonical` | 1 | 0.7 | matches the declared objective | 1.0e-15 |
| `equivalent_reduction` | 1 | 0.7 | matches the declared objective | 1.0e-15 |
| `distribution_kl` | 1 | 0.7 | matches the declared objective | 1.0e-15 |
| `frozen_encoder` | 1 | n/a | matches the declared objective | 1.3e-15 |
| `beta_all` | 0.7 | 0.7 | reconstruction weight 0.7 (declared 1) | 2.1e-15 |
| `kl_omitted` | 1 | 0 | KL weight 0 (declared 0.7) | 1.1e-15 |
| `kl_sign` | 1 | -0.7 | KL weight -0.7 (declared 0.7) | 1.1e-15 |
| `detach_recon` | 0 | 0.7 | reconstruction weight 0 (declared 1) | 2.2e-14 |

### DDPM: confusion matrix (rows: true variant, columns: diagnosis)

| True \ diagnosed | correct | target_x0 | reduction_sum | target_bias | detach_pred |
|---|---|---|---|---|---|
| correct | 80 | 0 | 0 | 0 | 0 |
| target_x0 | 0 | 20 | 0 | 0 | 0 |
| reduction_sum | 0 | 0 | 20 | 0 | 0 |
| target_bias | 0 | 0 | 0 | 20 | 0 |
| detach_pred | 0 | 0 | 0 | 0 | 20 |

Correctly labelled: 160/160.

Mean fitted coefficients and the diagnosis text for the first probe:

| Variant | c_pred | c_eps | c_x0 | c_1 | Diagnosis | Max fit residual |
|---|---|---|---|---|---|---|
| `canonical` | 1 | -1 | 0 | 0 | matches the declared objective | 1.5e-15 |
| `equivalent_reduction` | 1 | -1 | 0 | 0 | matches the declared objective | 1.5e-15 |
| `weighted_mse` | 1 | -1 | 0 | 0 | matches the declared objective | 1.4e-15 |
| `microbatch_equivalent` | 1 | -1 | 0 | 0 | matches the declared objective | 1.2e-15 |
| `target_x0` | 1 | 0 | -1 | 0 | target = 1 x0 (declared eps) | 5.4e-15 |
| `reduction_sum` | 3072 | -3072 | 0 | 0 | loss scaled by 3072 | 1.2e-15 |
| `target_bias` | 1 | -1 | 0 | -0.1 | target = 1 eps + 0.1 (declared eps) | 1.4e-15 |
| `detach_pred` | - | - | - | - | no gradient reaches the prediction | - |

## A3: detection floor with weak mutants

5 seeds x 2 implementations per cell, canonical model at random init, eps in {0, 1e-10, ..., 1e-1}. Tolerances as in E1: float64 atol 1e-7 / rtol 1e-5, float32 1e-5 / 1e-3 (input tolerance 1e-5). Each cell is the smallest eps from which the check fails on every probe for every larger eps, with the alarms at eps = 0 (false alarms) in brackets.

| Mutant | dtype | M floor | C1 floor |
|---|---|---|---|
| vae `kl_weight` | float64 | 1e-04 (0/10 at 0) | 1e-04 (0/10 at 0) |
| vae `kl_weight` | float32 | 1e-02 (0/10 at 0) | 1e-02 (0/10 at 0) |
| vae `beta_on_recon` | float64 | 1e-04 (0/10 at 0) | 1e-08 (0/10 at 0) |
| vae `beta_on_recon` | float32 | 1e-02 (0/10 at 0) | 1e-06 (0/10 at 0) |
| vae `recon_weight` | float64 | 1e-05 (0/10 at 0) | never (0/10 at 0) |
| vae `recon_weight` | float32 | 1e-03 (0/10 at 0) | never (0/10 at 0) |
| vae `loss_scale` | float64 | 1e-04 (0/10 at 0) | 1e-04 (0/10 at 0) |
| vae `loss_scale` | float32 | 1e-02 (0/10 at 0) | 1e-02 (0/10 at 0) |
| ddpm `target_mix` | float64 | 1e-05 (0/10 at 0) | 1e-03 (0/10 at 0) |
| ddpm `target_mix` | float32 | 1e-03 (0/10 at 0) | 1e-01 (0/10 at 0) |
| ddpm `target_bias` | float64 | 1e-05 (0/10 at 0) | never (0/10 at 0) |
| ddpm `target_bias` | float32 | 1e-03 (0/10 at 0) | never (0/10 at 0) |
| ddpm `loss_scale` | float64 | 1e-04 (0/10 at 0) | 1e-03 (0/10 at 0) |
| ddpm `loss_scale` | float32 | 1e-02 (0/10 at 0) | 1e-01 (0/10 at 0) |

For comparison, E3 trains the correct loss at beta = 0.3 and 1.0, i.e. KL-weight errors of about 57% and 43%, and reports how much those change the trained model.

## A5a + A6: sample quality from the prior and from a fitted Gaussian mixture

Feature classifier: small CNN trained 2 epochs on the E3 training split; validation accuracy 0.9816, test accuracy 0.9839. FID on its 128-d features, 10000 samples against the 10,000 test images (lower is better). Real training images score 1.31. Ranges are over seeds [17, 29, 43].

| Model | FID, samples from N(0, I) | FID, samples from a 10-component GMM on the codes |
|---|---|---|
| `canonical` | 258.63 to 283.55 | 137.83 to 143.06 |
| `beta_all` | 247.27 to 261.08 | 143.21 to 149.63 |
| `kl_omitted` | 816.97 to 894.90 | 145.81 to 152.23 |
| `kl_sign` | 840.47 to 1108.51 | 941.96 to 1151.06 |
| `detach_recon` | 1178.29 to 1183.90 | 1240.20 to 1243.75 |
| `sweep_b0` | 816.97 to 894.90 | 145.81 to 152.23 |
| `sweep_b0.1` | 409.82 to 463.82 | 131.32 to 146.99 |
| `sweep_b0.3` | 294.61 to 328.87 | 138.28 to 148.20 |
| `sweep_b1` | 247.27 to 261.08 | 143.21 to 149.63 |
| `sweep_b2` | 242.08 to 262.36 | 161.41 to 175.01 |
| `sweep_b4` | 268.08 to 288.57 | 216.12 to 229.59 |

- `a5_prior_samples.png`, `a5_gmm_samples.png`: 64 samples per model; rows canonical, beta_all, kl_omitted, kl_sign, detach_recon; columns seeds.

## A5b: catching the KL-omitted error at step k

Seeds [17, 29, 43]. Each run trains on R for k steps, then on R + 0.7K for 5000 steps with the same Adam state. Gaps are the test metric minus the k = 0 (correct) run of the same seed, averaged over seeds. Recovery is the number of corrected steps until the declared objective on the 5,000 validation images is within 1% of the k = 0 run's final value (evaluated every 250 steps). Extra steps = k + mean recovery − mean recovery at k = 0: the training a late fix costs compared with catching the error before the first step.

| k (steps before the fix) | Δ R + 0.7K | Δ R | Δ K | Δ KL(q(z) ‖ prior) | Recovery (corrected steps, per seed) | Extra steps |
|---|---|---|---|---|---|---|
| 0 | +0.00 | +0.00 | +0.00 | +0.000 | 4500, 4500, 4500 | 0 |
| 500 | +1.02 | +1.06 | -0.07 | +0.012 | never, 4500, 5000 | - |
| 1000 | +1.67 | +1.66 | +0.01 | +0.023 | never, never, never | - |
| 2500 | +0.84 | +0.60 | +0.34 | +0.037 | 5000, 4250, 5000 | 2750 |
| 5000 | -0.39 | -0.70 | +0.44 | +0.057 | 4000, 3000, 3500 | 4000 |

- `a5b_fix_at_k.png`: declared objective and aggregate-posterior KL against steps since the fix.
