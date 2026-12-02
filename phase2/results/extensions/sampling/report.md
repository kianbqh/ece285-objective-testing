# Sampling interventions on frozen MNIST diffusion models

Each table cell spans the three paired training seeds 17, 29 and 43. Each condition used 10,000 generated images, initial noise seed 5050, 100 DDIM steps and the original MNIST classifier. The same clean sample set is shared by both doses within a training seed.

| Dose | Sampler condition | Feature FD | Pixel mean | FD gap closed |
|---|---|---:|---:|---:|
| 0.01 | clean | 20.65–26.07 | 0.1629–0.1650 | — |
| 0.01 | clean_plus | 51.73–67.33 | 0.1882–0.1918 | — |
| 0.01 | biased | 51.92–64.22 | 0.1881–0.1908 | — |
| 0.01 | post_brightness | 50.52–62.83 | 0.1629–0.1650 | 3.3–4.8% |
| 0.01 | known_minus | 20.73–25.34 | 0.1630–0.1645 | 99.8–101.9% |
| 0.01 | diagnosed_minus | 20.73–25.34 | 0.1630–0.1645 | 99.8–101.9% |
| 0.03 | clean | 20.65–26.07 | 0.1629–0.1650 | — |
| 0.03 | clean_plus | 198.47–254.73 | 0.2867–0.3284 | — |
| 0.03 | biased | 189.05–224.97 | 0.2832–0.3209 | — |
| 0.03 | post_brightness | 274.27–345.91 | 0.1629–0.1650 | -59.2–-43.6% |
| 0.03 | known_minus | 20.78–24.93 | 0.1631–0.1634 | 99.9–100.6% |
| 0.03 | diagnosed_minus | 20.78–24.93 | 0.1631–0.1634 | 99.9–100.6% |

At +0.01, adding the dose to a correctly trained model changed feature FD by 29.28–41.25 relative to its paired clean run. The final-brightness control scored 28.23–37.49 FD units above the per-step estimated correction across the three seeds.

At +0.03, adding the dose to a correctly trained model changed feature FD by 176.01–234.08 relative to its paired clean run. The final-brightness control scored 252.81–325.13 FD units above the per-step estimated correction across the three seeds.


The fraction of the gap closed is (biased FD − adjusted FD) / (biased FD − clean FD) within each training seed, reported when the denominator is positive. Values above 100% are possible if an adjusted model scores below its paired clean model. FD is the Fréchet distance in this MNIST classifier’s features. It is sensitive to the feature extractor and does not directly measure human judgments.

The post-generation control selects one common shift for all final images of a condition by bisection after clipping to [0, 1]. This control uses the clean mean of the same training seed. The per-step interventions add their shift to the model's noise prediction before computing and clipping the clean-image estimate in each DDIM update.

## Predictions on fixed validation inputs

Each probe uses the same 1,000 held-out images at validation positions 1000–1999, with noise seed 79231. The difference is biased prediction minus clean prediction. Remaining RMS measures the pixelwise difference after removing the known training dose.

| Dose | Timestep | Mean difference | Remaining RMS |
|---|---:|---:|---:|
| 0.01 | 50 | 0.00990–0.01001 | 0.00662–0.00839 |
| 0.01 | 500 | 0.00990–0.01019 | 0.00458–0.00504 |
| 0.01 | 950 | 0.00988–0.01018 | 0.00097–0.00116 |
| 0.03 | 50 | 0.02965–0.02989 | 0.01569–0.02000 |
| 0.03 | 500 | 0.02980–0.03030 | 0.00967–0.01152 |
| 0.03 | 950 | 0.02975–0.03017 | 0.00220–0.00260 |

[Paired results per seed](paired.csv) · [Teacher-forced results per seed](teacher.csv) · [Paired figure](paired_sampling.png) · [Paired sample strips](paired_samples.png) · [Sample grids](images) · [Input hashes](manifest.json) · [Replay audit](replay.json)

The earlier pilot showed a brightness effect for one seed. The coefficients sent to the diagnosed arm were locked using anonymous loss-function calls before this sampling arm ran. The doses and training checkpoints were already known within the project.
