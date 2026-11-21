# C2: cost of each check

CPU (4 threads), median of 7 repeats after a warm-up (S-grad: fewer). Checks run on the E1 probe (batch 4, float64); a training step is one Adam step of the same model at batch 64 in float32.

| Family | Impl. | Check | ms | Training steps |
|---|---|---|---|---|
| vae | A | S-finite | 1.5 | 0.6 |
| vae | A | S-grad | 35.9 | 14.7 |
| vae | A | M | 2.9 | 1.2 |
| vae | A | Decoder rule | 2.3 | 1.0 |
| vae | A | Encoder rule | 2.9 | 1.2 |
| vae | A | C1 | 5.1 | 2.1 |
| vae | A | one training step (batch 64, float32) | 2.4 | 1 |
| vae | B | S-finite | 2.9 | 0.4 |
| vae | B | S-grad | 48.7 | 7.1 |
| vae | B | M | 5.1 | 0.7 |
| vae | B | Decoder rule | 4.6 | 0.7 |
| vae | B | Encoder rule | 5.8 | 0.8 |
| vae | B | C1 | 9.2 | 1.4 |
| vae | B | one training step (batch 64, float32) | 6.8 | 1 |
| ddpm | A | S-finite | 13.0 | 0.4 |
| ddpm | A | S-grad | 122.0 | 3.7 |
| ddpm | A | M | 21.4 | 0.7 |
| ddpm | A | Fixed-x_t rule | 34.4 | 1.1 |
| ddpm | A | C1 | 34.2 | 1.0 |
| ddpm | A | one training step (batch 64, float32) | 32.7 | 1 |
| ddpm | B | S-finite | 19.1 | 0.3 |
| ddpm | B | S-grad | 154.6 | 2.1 |
| ddpm | B | M | 29.4 | 0.4 |
| ddpm | B | Fixed-x_t rule | 43.7 | 0.6 |
| ddpm | B | C1 | 45.1 | 0.6 |
| ddpm | B | one training step (batch 64, float32) | 72.8 | 1 |

Median per-check time recorded in the E1 and sweep rows (CUDA, batch 4, float64, canonical variant, includes gradcheck setup):

| Family | Impl. | Check | ms |
|---|---|---|---|
| ddpm | A | Fixed-x_t rule | 41.4 |
| ddpm | A | M | 109.9 |
| ddpm | A | S-finite | 20.2 |
| ddpm | A | S-grad | 153.2 |
| ddpm | B | Fixed-x_t rule | 39.3 |
| ddpm | B | M | 76.6 |
| ddpm | B | S-finite | 17.0 |
| ddpm | B | S-grad | 171.5 |
| vae | A | Decoder rule | 9.6 |
| vae | A | Encoder rule | 17.7 |
| vae | A | M | 35.5 |
| vae | A | S-finite | 9.7 |
| vae | A | S-grad | 72.2 |
| vae | B | Decoder rule | 12.5 |
| vae | B | Encoder rule | 20.3 |
| vae | B | M | 52.2 |
| vae | B | S-finite | 12.1 |
| vae | B | S-grad | 101.6 |
