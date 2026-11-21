# A4: diagnosis from gradients at the probe point

320 probes (10 seeds x 2 implementations x 16 variants), float64, random init. Fit tolerance 1e-06 (relative residual); coefficient tolerance 0.0001.

## VAE: confusion matrix (rows: true variant, columns: diagnosis)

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

## DDPM: confusion matrix (rows: true variant, columns: diagnosis)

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
