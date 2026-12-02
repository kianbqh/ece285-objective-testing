# Three scalar loss queries on a pinned diffusion library

Seventy float64 CPU probes used 10 fixed CIFAR-10 minibatches for each of seven upstream source versions. All versions went through the native public forward and its training objective. Each scalar evaluation overrode the U-Net prediction with a known tensor. The mathematical reference and gradient regression instead used the ordinary U-Net output.

| Source version | Three-point projected shift (range) | Shift flag | Zero-loss flag | Math reference flag | Gradient fit, signed offset or status |
|---|---:|---:|---:|---:|---|
| clean | 0 (within 1e-12) | 0/10 | 0/10 | 0/10 | 0 (within 1e-12) |
| target_bias | 0.1 | 10/10 | 10/10 | 10/10 | 0.1 |
| reduction_sum | 0 (within 1e-12) | 0/10 | 0/10 | 10/10 | outside_unit_eps_model |
| detach_pred | 0 (within 1e-12) | 0/10 | 0/10 | 10/10 | no_gradient |
| target_x0 | -0.22279 to 0.18212 | 10/10 | 10/10 | 10/10 | outside_unit_eps_model |
| bias_negative | -0.03 | 10/10 | 10/10 | 10/10 | -0.03 |
| bias_positive | 0.01 | 10/10 | 10/10 | 10/10 | 0.01 |

Across the clean and three prespecified uniform-target conditions, the largest absolute error in the three-point estimate was 6.94e-17 (40 probes).

The scalar shift flag uses |estimate| > 1e-6. The one-query baseline flags |loss at the true noise| > 1e-7. The same central measurement was reused for this baseline. The mathematical reference compares the declared epsilon-MSE value and parameter gradients with the independently evaluated reference. The regression fits coefficients of prediction, noise, clean image and a constant to the output gradient. A signed offset is reported only when coefficients and residual support a unit-scale, epsilon-target model.

The x0-target row measures a batch-specific projection of x0 minus noise onto the uniform direction. Its number is not a uniform target-bias diagnosis. Pixel summation and output detachment preserve the scalar minimum under output replacement. The independent reference flags both. These are counterexamples to using a zero projected shift as evidence that a training objective is correct.

The clean and four E2 variants were validated against the archived source digests. The signed-dose extensions used the pinned clean source with a single replacement in the noise-target assignment. Every worker record contains the import identity, digests, three queried values and ordinary-forward decisions. The separate blinded local challenge supplies the sampling corrections.
