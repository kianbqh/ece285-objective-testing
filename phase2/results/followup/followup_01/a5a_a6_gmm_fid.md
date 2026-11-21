# A5a + A6: sample quality from the prior and from a fitted Gaussian mixture

Feature classifier: small CNN trained 2 epochs on the E3 training split; validation accuracy 0.9816, test accuracy 0.9839. FID on its 128-d features, 10000 samples against the 10,000 test images (lower is better). Real training images score 1.31. Ranges are over seeds [17, 29, 43].

| Model | FID, samples from N(0, I) | FID, samples from a 10-component GMM on the codes |
|---|---|---|
| `canonical` | 258.63 to 283.55 | 137.83 to 143.06 |
| `beta_all` | 247.27 to 261.08 | 143.21 to 149.63 |
| `kl_omitted` | 816.97 to 894.90 | 145.81 to 152.23 |
| `kl_sign` | 840.47 to 1108.51 | 941.96 to 1151.06 |
| `detach_recon` | 1178.29 to 1183.90 | 1240.20 to 1243.75 |
| `sweep_b0` | 816.97 to 894.90 | 145.81 to 152.23 |
| `sweep_b0.1` | 409.82 to 463.82 | 131.32 to 146.99 |
| `sweep_b0.3` | 294.61 to 328.87 | 138.28 to 148.20 |
| `sweep_b1` | 247.27 to 261.08 | 143.21 to 149.63 |
| `sweep_b2` | 242.08 to 262.36 | 161.41 to 175.01 |
| `sweep_b4` | 268.08 to 288.57 | 216.12 to 229.59 |

- `a5_prior_samples.png`, `a5_gmm_samples.png`: 64 samples per model; rows canonical, beta_all, kl_omitted, kl_sign, detach_recon; columns seeds.
