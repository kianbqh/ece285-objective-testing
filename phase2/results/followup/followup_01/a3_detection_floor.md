# A3: detection floor with weak mutants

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
