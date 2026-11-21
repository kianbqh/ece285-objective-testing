# E1 sweep report

31360 complete probes of 31360 recorded; 0 with runner errors.

Cells give status counts over probes (F = fail = detected, P = pass, IE = insufficient evidence, GAP = pass with gaps, INC = inconclusive, ERR = execution failure). `≠T1` marks cells where some probes differ from the Table 1 prediction.

## L1: many seeds (random init, float64)

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | n/a [0.00,0.01] | P 400/400 [0.00,0.01] |
| DDPM `detach_pred` | 400 | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | n/a [0.00,0.01] | F 400/400 [0.99,1.00] |
| DDPM `equivalent_reduction` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | n/a [0.00,0.01] | P 400/400 [0.00,0.01] |
| DDPM `microbatch_equivalent` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | n/a [0.00,0.01] | P 400/400 [0.00,0.01] |
| DDPM `reduction_sum` | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | n/a [0.00,0.01] | F 400/400 [0.99,1.00] |
| DDPM `target_bias` | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | P 400/400 [0.00,0.01] | n/a [0.00,0.01] | P 400/400 [0.00,0.01] |
| DDPM `target_x0` | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | n/a [0.00,0.01] | F 400/400 [0.99,1.00] |
| DDPM `weighted_mse` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | n/a [0.00,0.01] | P 400/400 [0.00,0.01] |
| VAE `beta_all` | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] |
| VAE `canonical` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] |
| VAE `detach_recon` | 400 | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | GAP 400/400 [0.00,0.01] |
| VAE `distribution_kl` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] |
| VAE `equivalent_reduction` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] |
| VAE `frozen_encoder` (correct) | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | n/a [0.00,0.01] | P 400/400 [0.00,0.01] |
| VAE `kl_omitted` | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] |
| VAE `kl_sign` | 400 | P 400/400 [0.00,0.01] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | P 400/400 [0.00,0.01] | F 400/400 [0.99,1.00] | F 400/400 [0.99,1.00] |

Brackets: 95% Wilson interval of the fail (detection) rate.

## L2: trained and designed model states

### forced_prior

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | IE 80/80 ≠T1 | GAP 80/80 ≠T1 |
| VAE `detach_recon` | 80 | F 80/80 ≠T1 | F 80/80 | F 80/80 | P 80/80 | IE 80/80 ≠T1 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | IE 80/80 ≠T1 | GAP 80/80 ≠T1 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | IE 80/80 ≠T1 | GAP 80/80 ≠T1 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | P 80/80 | P 80/80 ≠T1 | P 80/80 | IE 80/80 ≠T1 | GAP 80/80 ≠T1 |
| VAE `kl_sign` | 80 | P 80/80 | P 80/80 | P 80/80 ≠T1 | P 80/80 | IE 80/80 ≠T1 | GAP 80/80 ≠T1 |

### step_0

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | F 80/80 | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### step_100

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | F 80/80 | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### step_1000

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | F 80/80 | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### step_5000

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | P 80/80 | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | F 80/80 | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | P 80/80 | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | P 80/80 | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

## L3: probe settings

### batch_1

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### batch_16

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### batch_2

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### batch_64

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### betas_0.3_0.7

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### betas_0.69_0.71

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### betas_0_1

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### betas_1_10

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | F 80/80 | F 80/80 |
| VAE `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `detach_recon` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | P 80/80 | GAP 80/80 |
| VAE `distribution_kl` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | P 80/80 | P 80/80 |
| VAE `frozen_encoder` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| VAE `kl_omitted` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |
| VAE `kl_sign` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | F 80/80 | F 80/80 |

### delta_0.001

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |

### delta_0.3

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |

### t_early

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |

### t_late

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |

### t_random

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |

### t_spread

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `detach_pred` | 80 | F 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `equivalent_reduction` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `microbatch_equivalent` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `reduction_sum` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `target_bias` | 80 | P 80/80 | skip | F 80/80 | P 80/80 | n/a | P 80/80 |
| DDPM `target_x0` | 80 | P 80/80 | skip | F 80/80 | F 80/80 | n/a | F 80/80 |
| DDPM `weighted_mse` (correct) | 80 | P 80/80 | skip | P 80/80 | P 80/80 | n/a | P 80/80 |

## L4: precision (statuses at the run-time tolerances)

### float32

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `detach_pred` | 160 | F 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `equivalent_reduction` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `microbatch_equivalent` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `reduction_sum` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `target_bias` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `target_x0` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `weighted_mse` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| VAE `beta_all` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | F 160/160 | F 160/160 |
| VAE `canonical` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `detach_recon` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | P 160/160 | GAP 160/160 |
| VAE `distribution_kl` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `equivalent_reduction` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `frozen_encoder` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| VAE `kl_omitted` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | F 160/160 | F 160/160 |
| VAE `kl_sign` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | F 160/160 | F 160/160 |

### float32_tf32

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `detach_pred` | 160 | F 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `equivalent_reduction` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `microbatch_equivalent` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `reduction_sum` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `target_bias` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `target_x0` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `weighted_mse` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| VAE `beta_all` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | F 160/160 | F 160/160 |
| VAE `canonical` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `detach_recon` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | P 160/160 | GAP 160/160 |
| VAE `distribution_kl` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `equivalent_reduction` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `frozen_encoder` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| VAE `kl_omitted` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | F 160/160 | F 160/160 |
| VAE `kl_sign` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | F 160/160 | F 160/160 |

### float64

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `detach_pred` | 160 | F 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `equivalent_reduction` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `microbatch_equivalent` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `reduction_sum` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `target_bias` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | n/a | P 160/160 |
| DDPM `target_x0` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | n/a | F 160/160 |
| DDPM `weighted_mse` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| VAE `beta_all` | 160 | P 160/160 | skip | F 160/160 | F 160/160 | F 160/160 | F 160/160 |
| VAE `canonical` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `detach_recon` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | P 160/160 | GAP 160/160 |
| VAE `distribution_kl` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `equivalent_reduction` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | P 160/160 | P 160/160 |
| VAE `frozen_encoder` (correct) | 160 | P 160/160 | skip | P 160/160 | P 160/160 | n/a | P 160/160 |
| VAE `kl_omitted` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | F 160/160 | F 160/160 |
| VAE `kl_sign` | 160 | P 160/160 | skip | F 160/160 | P 160/160 | F 160/160 | F 160/160 |

## L4: tolerance grid

False-alarm rate over correct-variant probes and detection rate per incorrect variant, for each (atol, rtol). The report's tolerances are 1e-7/1e-5 in float64 and 1e-5/1e-3 in float32.

| Precision | Method | atol | rtol | False alarms | No verdict (correct) | vae/beta_all | vae/kl_omitted | vae/kl_sign | vae/detach_recon | ddpm/target_x0 | ddpm/reduction_sum | ddpm/target_bias | ddpm/detach_pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| float32 | C0 | 1e-09 | 1e-07 | 0.500 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32 | Enc. | 1e-09 | 1e-07 | 0.375 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32 | C1 | 1e-09 | 1e-07 | 0.875 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32 | C0 | 1e-07 | 1e-05 | 0.250 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.50 | 1.00 |
| float32 | Enc. | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32 | C1 | 1e-07 | 1e-05 | 0.250 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.50 | 1.00 |
| float32 | C0 | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32 | Enc. | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32 | C1 | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32 | C0 | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32 | Enc. | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32 | C1 | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32 | C0 | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32 | Enc. | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32 | C1 | 0.0001 | 0.01 | 0.000 | 0.488 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32 | C0 | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 0.62 | 1.00 | 0.00 | 0.51 |
| float32 | Enc. | 0.001 | 0.1 | 0.000 | 0.120 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32 | C1 | 0.001 | 0.1 | 0.000 | 0.620 | 1.00 | 1.00 | 1.00 | 0.00 | 0.62 | 1.00 | 0.00 | 0.51 |
| float32 | M | 1e-09 | 1e-07 | 0.545 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32 | M | 1e-07 | 1e-05 | 0.034 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32 | M | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32 | M | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32 | M | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | C0 | 1e-09 | 1e-07 | 0.500 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | Enc. | 1e-09 | 1e-07 | 0.375 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32_tf32 | C1 | 1e-09 | 1e-07 | 0.875 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | C0 | 1e-07 | 1e-05 | 0.250 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.50 | 1.00 |
| float32_tf32 | Enc. | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32_tf32 | C1 | 1e-07 | 1e-05 | 0.250 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.50 | 1.00 |
| float32_tf32 | C0 | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32_tf32 | Enc. | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32_tf32 | C1 | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32_tf32 | C0 | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32_tf32 | Enc. | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32_tf32 | C1 | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32_tf32 | C0 | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32_tf32 | Enc. | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32_tf32 | C1 | 0.0001 | 0.01 | 0.000 | 0.488 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32_tf32 | C0 | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 0.62 | 1.00 | 0.00 | 0.51 |
| float32_tf32 | Enc. | 0.001 | 0.1 | 0.000 | 0.120 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32_tf32 | C1 | 0.001 | 0.1 | 0.000 | 0.620 | 1.00 | 1.00 | 1.00 | 0.00 | 0.62 | 1.00 | 0.00 | 0.51 |
| float32_tf32 | M | 1e-09 | 1e-07 | 0.545 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | M | 1e-07 | 1e-05 | 0.034 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | M | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | M | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | M | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | C0 | 1e-09 | 1e-07 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | Enc. | 1e-09 | 1e-07 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float64 | C1 | 1e-09 | 1e-07 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | C0 | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | Enc. | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float64 | C1 | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | C0 | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | Enc. | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float64 | C1 | 1e-06 | 0.0001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | C0 | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | Enc. | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float64 | C1 | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | C0 | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | Enc. | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float64 | C1 | 0.0001 | 0.01 | 0.000 | 0.482 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | C0 | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 0.65 | 1.00 | 0.00 | 0.50 |
| float64 | Enc. | 0.001 | 0.1 | 0.000 | 0.115 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float64 | C1 | 0.001 | 0.1 | 0.000 | 0.615 | 1.00 | 1.00 | 1.00 | 0.00 | 0.65 | 1.00 | 0.00 | 0.50 |
| float64 | M | 1e-09 | 1e-07 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

DDPM network-input residual (inconclusive probes per input tolerance):

| Precision | Probes | Max residual | tol 1e-08 | tol 1e-06 | tol 1e-05 | tol 0.0001 |
|---|---|---|---|---|---|---|
| float32 | 1280 | 6.20e-06 | 1280 | 1280 | 0 | 0 |
| float32_tf32 | 1280 | 6.20e-06 | 1280 | 1280 | 0 | 0 |
| float64 | 1280 | 5.55e-15 | 0 | 0 | 0 | 0 |

