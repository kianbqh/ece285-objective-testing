# A1: check ablation and minimal suites

6496 probes (E1 plus sweep L1). A check catches a bug if it fails on every probe of that bug.

## Which checks catch each bug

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

## Each check alone

| Check | Bugs caught (of 8) | False alarms / correct probes |
|---|---|---|
| S-finite | 1 | 0/3248 |
| S-grad | 2 | 0/3248 |
| M | 8 | 0/3248 |
| C0 | 4 | 0/3248 |
| Enc. | 3 | 0/1218 |
| C1 | 6 | 0/3248 |

## Smallest suites with no false alarms

- With M: 8/8 bugs; smallest sets: {M}.
- Without M (gradient checks and relations only): 7/8 bugs; smallest sets: {S-grad, C1}. Missed by every reference-free check: ddpm target_bias.
