# E1 observed coverage

96 evaluations. ✓ = fail on every probe (detected), -- = pass on every probe (a miss for incorrect variants, no false alarm for correct ones), IE = insufficient evidence / pass with gaps, n/a = not applicable. Mixed cells give counts per status; '(pred X)' marks a cell that differs from Table 1.

| Variant | Label | S-finite | S-grad | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|---|
| VAE `beta_all` | incorrect | -- | -- | ✓ | ✓ | ✓ | ✓ |
| VAE `kl_omitted` | incorrect | -- | -- | ✓ | -- | ✓ | ✓ |
| VAE `kl_sign` | incorrect | -- | -- | ✓ | -- | ✓ | ✓ |
| VAE `detach_recon` | incorrect | -- | ✓ | ✓ | -- | -- | IE |
| VAE `canonical` | correct | -- | -- | -- | -- | -- | -- |
| VAE `equivalent_reduction` | correct | -- | -- | -- | -- | -- | -- |
| VAE `distribution_kl` | correct | -- | -- | -- | -- | -- | -- |
| VAE `frozen_encoder` | correct | -- | -- | -- | -- | n/a | -- |
| DDPM `target_x0` | incorrect | -- | -- | ✓ | ✓ | n/a | ✓ |
| DDPM `reduction_sum` | incorrect | -- | -- | ✓ | ✓ | n/a | ✓ |
| DDPM `target_bias` | incorrect | -- | -- | ✓ | -- | n/a | -- |
| DDPM `detach_pred` | incorrect | ✓ | ✓ | ✓ | ✓ | n/a | ✓ |
| DDPM `canonical` | correct | -- | -- | -- | -- | n/a | -- |
| DDPM `equivalent_reduction` | correct | -- | -- | -- | -- | n/a | -- |
| DDPM `weighted_mse` | correct | -- | -- | -- | -- | n/a | -- |
| DDPM `microbatch_equivalent` | correct | -- | -- | -- | -- | n/a | -- |

## Ablation

Incorrect variants are counted out of those where the check applies; a variant is detected when every probe fails, and 'No verdict' means insufficient evidence, pass with gaps, inconclusive, or execution failure. False alarms count correct variants with any failing probe.

| Method | Applies to (incorrect) | Detected | Some probes | Missed | No verdict | Not applicable | False alarms / correct applicable |
|---|---|---|---|---|---|---|---|
| S-finite | 8 | 1 | 0 | 7 | 0 | 0 | 0 / 8 |
| S-grad | 8 | 2 | 0 | 6 | 0 | 0 | 0 / 8 |
| M | 8 | 8 | 0 | 0 | 0 | 0 | 0 / 8 |
| C0 | 8 | 4 | 0 | 4 | 0 | 0 | 0 / 8 |
| Enc. | 4 | 3 | 0 | 1 | 0 | 4 | 0 / 3 |
| C1 | 8 | 6 | 0 | 1 | 1 | 0 | 0 / 8 |

All predictions matched: **True** (0 mismatched cells).
