# Supplemental MNIST test before source disclosure

We used the course project's pre-existing 940,577-parameter unconditional U-Net trained on MNIST with canonical epsilon prediction, seed 17, EMA weights. The original and test schedules both use 1,000 linearly spaced betas from 0.0001 to 0.02. The saved denoiser and the course classifier were loaded strictly. Both historical samplers used the exact same frozen weights, paired initial RNG seeds 17, 29 and 43, and native ancestral sampling. Each cell contains all eight unselected outputs. This reuses trained course weights; the historical repository's original training dataset and model checkpoint were not reproduced.

| Measure across 24 outputs per label | A | B |
| --- | ---: | ---: |
| Mean classifier confidence | 0.8865 | 0.5247 |
| Mean nearest-real classifier-feature distance, lower is closer | 11.2934 | 10.3547 |
| Mean image intensity | 0.1393 | 0.1429 |

All three seeds had lower confidence under B. All three sheets show recognizable strokes or digits under A versus mostly blank backgrounds with scattered points or high-contrast noise under B. The feature-distance statistic favored A only for seed 17 and favored B for the other two; the small-sample MNIST comparison is visual and illustrative. The quantitative distribution claim uses the known-mixture W1 test. Inputs, weights, and output scoring were fixed before samples were viewed. The already sealed diagnosis is unchanged.
