# A5a + A6: sample quality from the prior and from a fitted Gaussian mixture

Feature classifier: small CNN trained 2 epochs on the E3 training split; validation accuracy 0.9816, test accuracy 0.9839. FID on its 128-d features, 10000 samples against the 10,000 test images (lower is better). Real training images score 1.31. Ranges are over seeds [17, 29, 43].

| Model | FID, samples from N(0, I) | FID, samples from a 10-component GMM on the codes |
|---|---|---|
| `canonical` | 125.45 to 129.21 | 65.89 to 67.18 |
| `beta_all` | 117.14 to 126.81 | 67.42 to 68.49 |
| `kl_omitted` | 473.14 to 1241.72 | 62.44 to 1147.15 |
| `kl_sign` | 1142.32 to 1198.19 | n/a |
| `detach_recon` | 1236.94 to 1269.79 | 1241.85 to 1275.26 |
| `sweep_b0` | 473.14 to 1241.72 | 62.44 to 1147.15 |
| `sweep_b0.1` | 154.45 to 196.68 | 53.12 to 65.19 |
| `sweep_b0.3` | 143.52 to 151.73 | 59.97 to 63.34 |
| `sweep_b1` | 116.03 to 127.61 | 67.56 to 69.82 |
| `sweep_b2` | 130.52 to 134.59 | 82.53 to 86.69 |
| `sweep_b4` | 168.97 to 178.64 | 113.43 to 132.49 |

- `a5_prior_samples.png`, `a5_gmm_samples.png`: 64 samples per model; rows canonical, beta_all, kl_omitted, kl_sign, detach_recon; columns seeds.
