# R1: real VAE loss bugs from public examples

MLP VAE A, latent size d = 8, 10 probes per version, float64, E1 tolerances. Declared objective: per-image R + K (beta = 1), batch mean. Cells count probes on which each check fails (flags the version). The diagnosis fits the gradient as a grad R + b grad K.

| Version (source) | Predicted | S-finite | M | C0 | Enc. | C1 | a | b | Diagnosis | Fit residual |
|---|---|---|---|---|---|---|---|---|---|---|
| [`examples_pre296`](https://github.com/pytorch/examples/pull/296) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 0.001276 | 0.001276 | whole loss scaled by 0.001276 | 2e-15 |
| [`examples_issue290`](https://github.com/pytorch/examples/issues/290) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 0.001276 | 0.125 | R weight 0.001276, KL weight 0.125: effective beta 98 (declared 1) | 3e-15 |
| [`examples_current`](https://github.com/pytorch/examples/blob/main/vae/main.py) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 4 | 4 | whole loss scaled by 4 | 1e-15 |
| [`keras_issue270`](https://github.com/keras-team/keras-io/issues/270) | flagged | 0/10 | 10/10 | 0/10 | 10/10 | 10/10 | 1 | 0.125 | R weight 1, KL weight 0.125: effective beta 0.125 (declared 1) | 1e-15 |
| [`examples_issue298`](https://github.com/pytorch/examples/issues/298) | pass | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 1 | 1 | matches the declared objective | 1e-15 |

With d = 8 here (20 in the original example), the issue-290 formula gives an effective beta of 784/d = 98 (39.2 in the original), and the keras formula 1/d = 0.125 (1/2 in the keras example's 2-d latent space).
