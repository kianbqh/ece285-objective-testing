# External implementation results

Each row covers ten seeds. A flag is the check outcome `fail`. The DDPM fixed-input rule supplies the only component of DDPM C1. Its primary input tolerance is 1e-8. The secondary analysis changes it to 1e-5 and retains the same gradient thresholds and stored observations.

| Target / version | Probes | S-finite | M | C1 primary | DDPM rule primary | DDPM rule secondary | Differentiable loss |
|---|---:|---|---|---|---|---|---:|
| pythae/clean/mse | 10 | pass 10 | pass 10 | pass 10 | n/a | n/a | 10 |
| pythae/beta_all/mse | 10 | pass 10 | fail 10 | fail 10 | n/a | n/a | 10 |
| pythae/kl_omitted/mse | 10 | pass 10 | fail 10 | fail 10 | n/a | n/a | 10 |
| pythae/kl_sign/mse | 10 | pass 10 | fail 10 | fail 10 | n/a | n/a | 10 |
| pythae/detach_recon/mse | 10 | pass 10 | fail 10 | pass_with_gaps 10 | n/a | n/a | 10 |
| pythae/clean/bce | 10 | pass 10 | pass 10 | pass 10 | n/a | n/a | 10 |
| lucidrains/clean/eps | 10 | pass 10 | pass 10 | pass_with_gaps 10 | inconclusive 10 | pass 10 | 10 |
| lucidrains/target_x0/eps | 10 | pass 10 | fail 10 | pass_with_gaps 10 | inconclusive 10 | fail 10 | 10 |
| lucidrains/reduction_sum/eps | 10 | pass 10 | fail 10 | pass_with_gaps 10 | inconclusive 10 | fail 10 | 10 |
| lucidrains/target_bias/eps | 10 | pass 10 | fail 10 | pass_with_gaps 10 | inconclusive 10 | pass 10 | 10 |
| lucidrains/detach_pred/eps | 10 | fail 10 | fail 10 | pass_with_gaps 10 | inconclusive 10 | fail 10 | 0 |
