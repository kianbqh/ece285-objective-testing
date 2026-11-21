# E1 sweep report

784 complete probes of 784 recorded; 0 with runner errors.

Cells give status counts over probes (F = fail = detected, P = pass, IE = insufficient evidence, GAP = pass with gaps, INC = inconclusive, ERR = execution failure). `≠T1` marks cells where some probes differ from the Table 1 prediction.

## L1: many seeds (random init, float64)

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | n/a [0.00,0.28] | P 10/10 [0.00,0.28] |
| DDPM `detach_pred` | 10 | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | n/a [0.00,0.28] | F 10/10 [0.72,1.00] |
| DDPM `equivalent_reduction` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | n/a [0.00,0.28] | P 10/10 [0.00,0.28] |
| DDPM `microbatch_equivalent` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | n/a [0.00,0.28] | P 10/10 [0.00,0.28] |
| DDPM `reduction_sum` | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | n/a [0.00,0.28] | F 10/10 [0.72,1.00] |
| DDPM `target_bias` | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | P 10/10 [0.00,0.28] | n/a [0.00,0.28] | P 10/10 [0.00,0.28] |
| DDPM `target_x0` | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | n/a [0.00,0.28] | F 10/10 [0.72,1.00] |
| DDPM `weighted_mse` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | n/a [0.00,0.28] | P 10/10 [0.00,0.28] |
| VAE `beta_all` | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] |
| VAE `canonical` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] |
| VAE `detach_recon` | 10 | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | GAP 10/10 [0.00,0.28] |
| VAE `distribution_kl` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] |
| VAE `equivalent_reduction` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] |
| VAE `frozen_encoder` (correct) | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | n/a [0.00,0.28] | P 10/10 [0.00,0.28] |
| VAE `kl_omitted` | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] |
| VAE `kl_sign` | 10 | P 10/10 [0.00,0.28] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | P 10/10 [0.00,0.28] | F 10/10 [0.72,1.00] | F 10/10 [0.72,1.00] |

Brackets: 95% Wilson interval of the fail (detection) rate.

## L2: trained and designed model states

### forced_prior

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | IE 2/2 ≠T1 | GAP 2/2 ≠T1 |
| VAE `detach_recon` | 2 | F 2/2 ≠T1 | F 2/2 | F 2/2 | P 2/2 | IE 2/2 ≠T1 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | IE 2/2 ≠T1 | GAP 2/2 ≠T1 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | IE 2/2 ≠T1 | GAP 2/2 ≠T1 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | P 2/2 | P 2/2 ≠T1 | P 2/2 | IE 2/2 ≠T1 | GAP 2/2 ≠T1 |
| VAE `kl_sign` | 2 | P 2/2 | P 2/2 | P 2/2 ≠T1 | P 2/2 | IE 2/2 ≠T1 | GAP 2/2 ≠T1 |

### step_0

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | F 2/2 | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### step_100

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | F 2/2 | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### step_1000

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | F 2/2 | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### step_5000

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | P 2/2 | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | F 2/2 | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | P 2/2 | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | P 2/2 | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

## L3: probe settings

### batch_1

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### batch_16

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### batch_2

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### batch_64

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### betas_0.3_0.7

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### betas_0.69_0.71

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### betas_0_1

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### betas_1_10

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | F 2/2 | F 2/2 |
| VAE `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `detach_recon` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | P 2/2 | GAP 2/2 |
| VAE `distribution_kl` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | P 2/2 | P 2/2 |
| VAE `frozen_encoder` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| VAE `kl_omitted` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |
| VAE `kl_sign` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | F 2/2 | F 2/2 |

### delta_0.001

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |

### delta_0.3

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |

### t_early

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |

### t_late

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |

### t_random

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |

### t_spread

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `detach_pred` | 2 | F 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `equivalent_reduction` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `microbatch_equivalent` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `reduction_sum` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `target_bias` | 2 | P 2/2 | skip | F 2/2 | P 2/2 | n/a | P 2/2 |
| DDPM `target_x0` | 2 | P 2/2 | skip | F 2/2 | F 2/2 | n/a | F 2/2 |
| DDPM `weighted_mse` (correct) | 2 | P 2/2 | skip | P 2/2 | P 2/2 | n/a | P 2/2 |

## L4: precision (statuses at the run-time tolerances)

### float32

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `detach_pred` | 4 | F 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `equivalent_reduction` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `microbatch_equivalent` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `reduction_sum` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `target_bias` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `target_x0` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `weighted_mse` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| VAE `beta_all` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | F 4/4 | F 4/4 |
| VAE `canonical` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `detach_recon` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | P 4/4 | GAP 4/4 |
| VAE `distribution_kl` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `equivalent_reduction` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `frozen_encoder` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| VAE `kl_omitted` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | F 4/4 | F 4/4 |
| VAE `kl_sign` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | F 4/4 | F 4/4 |

### float32_tf32

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `detach_pred` | 4 | F 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `equivalent_reduction` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `microbatch_equivalent` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `reduction_sum` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `target_bias` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `target_x0` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `weighted_mse` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| VAE `beta_all` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | F 4/4 | F 4/4 |
| VAE `canonical` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `detach_recon` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | P 4/4 | GAP 4/4 |
| VAE `distribution_kl` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `equivalent_reduction` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `frozen_encoder` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| VAE `kl_omitted` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | F 4/4 | F 4/4 |
| VAE `kl_sign` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | F 4/4 | F 4/4 |

### float64

| Variant | n | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| DDPM `canonical` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `detach_pred` | 4 | F 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `equivalent_reduction` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `microbatch_equivalent` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `reduction_sum` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `target_bias` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | n/a | P 4/4 |
| DDPM `target_x0` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | n/a | F 4/4 |
| DDPM `weighted_mse` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| VAE `beta_all` | 4 | P 4/4 | skip | F 4/4 | F 4/4 | F 4/4 | F 4/4 |
| VAE `canonical` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `detach_recon` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | P 4/4 | GAP 4/4 |
| VAE `distribution_kl` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `equivalent_reduction` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | P 4/4 | P 4/4 |
| VAE `frozen_encoder` (correct) | 4 | P 4/4 | skip | P 4/4 | P 4/4 | n/a | P 4/4 |
| VAE `kl_omitted` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | F 4/4 | F 4/4 |
| VAE `kl_sign` | 4 | P 4/4 | skip | F 4/4 | P 4/4 | F 4/4 | F 4/4 |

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
| float32 | C1 | 0.0001 | 0.01 | 0.000 | 0.500 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32 | C0 | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.50 |
| float32 | Enc. | 0.001 | 0.1 | 0.000 | 0.188 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32 | C1 | 0.001 | 0.1 | 0.000 | 0.688 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.50 |
| float32 | M | 1e-09 | 1e-07 | 0.531 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32 | M | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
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
| float32_tf32 | C1 | 0.0001 | 0.01 | 0.000 | 0.500 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float32_tf32 | C0 | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.50 |
| float32_tf32 | Enc. | 0.001 | 0.1 | 0.000 | 0.188 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float32_tf32 | C1 | 0.001 | 0.1 | 0.000 | 0.688 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0.50 |
| float32_tf32 | M | 1e-09 | 1e-07 | 0.531 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float32_tf32 | M | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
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
| float64 | C1 | 0.0001 | 0.01 | 0.000 | 0.500 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| float64 | C0 | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 | 0.75 | 1.00 | 0.00 | 0.50 |
| float64 | Enc. | 0.001 | 0.1 | 0.000 | 0.094 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| float64 | C1 | 0.001 | 0.1 | 0.000 | 0.594 | 1.00 | 1.00 | 1.00 | 0.00 | 0.75 | 1.00 | 0.00 | 0.50 |
| float64 | M | 1e-09 | 1e-07 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 1e-07 | 1e-05 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 1e-05 | 0.001 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 0.0001 | 0.01 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| float64 | M | 0.001 | 0.1 | 0.000 | 0.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

DDPM network-input residual (inconclusive probes per input tolerance):

| Precision | Probes | Max residual | tol 1e-08 | tol 1e-06 | tol 1e-05 | tol 0.0001 |
|---|---|---|---|---|---|---|
| float32 | 32 | 4.47e-06 | 32 | 32 | 0 | 0 |
| float32_tf32 | 32 | 4.47e-06 | 32 | 32 | 0 | 0 |
| float64 | 32 | 4.97e-15 | 0 | 0 | 0 | 0 |

