# Anonymous scalar-loss challenge

An estimator frozen at `ecd43a7` received a noise tensor and a callback returning the scalar loss for a proposed prediction. A separate runner held the ID mapping. At each of six seeds it generated one fixed float64 batch and queried ten candidate callbacks at offsets −0.05, 0 and +0.05. The three E3 callbacks used the actual loss entry point that trained the archived diffusion models. Other callbacks provided positive controls and examples where a single direction carries little information.

| Challenge family | Conditions | Observations | Measured result |
|---|---:|---:|---|
| Archived clean, +0.01 and +0.03 | 3 | 18 | The clean projection was zero to roundoff. Both signed-dose medians recovered the training-target shifts. |
| Altered constant displacement, positive scaling or additive loss baseline | 5 | 30 | All projected centers agreed with the declared displacements within 1e-6, including the negative displacements. |
| Opposite ±0.04 offsets on alternating image columns | 1 | 6 | The projection was zero to roundoff. The one-point and full mathematical checks flagged all six losses. |
| Constant scalar objective | 1 | 6 | Zero curvature caused six abstentions. |

The sampler consumed the full precision medians 0.009999999999999995 and 0.029999999999999995. Their use tests whether the measured displacement can explain outcomes on previously trained models. Original training doses were already documented, and the callbacks were masked procedurally between assistant roles. The source, reference formulas and answer key are included for reproduction.

[Raw scalar calls and comparison checks](anonymous_results.csv) · [Per-case estimates](revealed.json) · [Sampler handoff](sampling_estimates.json) · [Challenge implementation](../../../extensions/challenge/loss_challenge.py)
