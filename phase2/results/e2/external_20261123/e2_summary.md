# E2: the E1 checks on external libraries

## lucidrains (ddpm)

Cells: observed statuses over probes; when they differ from the E1 verdict for the same bug, the E1 verdict is given in brackets. The clean rows include every --settings variant.

| Version | Probes | S-finite | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|
| `clean` | 10 | pass 10 | pass 10 | inconclusive 10 (E1: pass) | not_applicable 10 | pass_with_gaps 10 (E1: pass) |
| `target_x0` | 10 | pass 10 | fail 10 | inconclusive 10 (E1: fail) | not_applicable 10 | pass_with_gaps 10 (E1: fail) |
| `reduction_sum` | 10 | pass 10 | fail 10 | inconclusive 10 (E1: fail) | not_applicable 10 | pass_with_gaps 10 (E1: fail) |
| `target_bias` | 10 | pass 10 | fail 10 | inconclusive 10 (E1: pass) | not_applicable 10 | pass_with_gaps 10 (E1: pass) |
| `detach_pred` | 10 | fail 10 | fail 10 | inconclusive 10 (E1: fail) | not_applicable 10 | pass_with_gaps 10 (E1: fail) |

## pythae (vae)

Cells: observed statuses over probes; when they differ from the E1 verdict for the same bug, the E1 verdict is given in brackets. The clean rows include every --settings variant.

| Version | Probes | S-finite | M | C0 | Enc. | C1 |
|---|---|---|---|---|---|---|
| `clean` | 20 | pass 20 | pass 20 | pass 20 | pass 20 | pass 20 |
| `beta_all` | 10 | pass 10 | fail 10 | fail 10 | fail 10 | fail 10 |
| `kl_omitted` | 10 | pass 10 | fail 10 | pass 10 | fail 10 | fail 10 |
| `kl_sign` | 10 | pass 10 | fail 10 | pass 10 | fail 10 | fail 10 |
| `detach_recon` | 10 | pass 10 | fail 10 | pass 10 | pass 10 | pass_with_gaps 10 |

## Probe accounting

| Target | Requested | Written | Missing | Excess | Incomplete |
|---|---|---|---|---|---|
| lucidrains | 50 | 50 | 0 | 0 | 0 |
| pythae | 60 | 60 | 0 | 0 | 0 |
