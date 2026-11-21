# A2: generic step-0 unit tests on the catalog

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

## Totals

| Check | Bugs caught on every probe (of 8) | False alarms / correct probes |
|---|---|---|
| Init loss | 1 | 0/160 |
| Params change | 2 | 0/160 |
| Overfit one batch | 2 | 0/160 |

Bugs caught by at least one generic check on every probe: vae `detach_recon`, ddpm `reduction_sum`, ddpm `detach_pred`.
