# Estimating a diffusion target offset with three loss values

The estimator controls the denoiser prediction on one fixed minibatch with known noise ε. It queries the complete candidate loss at predictions ε−h, ε and ε+h, using h=0.05. It needs three scalar values, the ability to substitute predictions, and fixed inputs and randomness across calls. It does not read a training gradient.

For a loss along this direction of the form L(d)=A(d−b)²+C, with A>0, define D=L(+h)+L(−h)−2L(0). The estimate is **b̂=h[L(−h)−L(+h)]/(2D)**. Positive loss rescaling, constant additions and unequal positive example weights preserve the center for a shared scalar bias. Nonfinite values or inadequate positive curvature produce an abstention. The frozen positive-curvature threshold is 32 times the scalar dtype's machine epsilon times the largest absolute queried value. The [estimator](estimator.py) was frozen at commit `ecd43a7` before opening the challenge results.

For a spatially varying target error, the estimate measures a weighted projection onto the all-ones direction. Opposing signs can cancel. Multiplying all losses by the pixel count or detaching the denoiser output changes training semantics while preserving that projected center. A nonzero estimate can also arise from an entirely different target such as x₀. A signed estimate has the interpretation of a scalar target bias only under the stated model. A three-point quadratic interpolation cannot establish that the entire loss is quadratic.

## Evidence

- [Anonymous native and controlled objectives](../../results/extensions/challenge/revealed.json). The challenge runner obtains the three measurements under opaque IDs before joining them to answer keys. Its native E3 objective estimates supply the paired sampling intervention.
- [Upstream comparisons](../../results/extensions/diagnostic/upstream.md). Seven pinned-library configurations each have ten new CPU/CIFAR-10 probe seeds. The prediction override runs through GaussianDiffusion's public forward and the library's own loss. Ordinary forwards on the same inputs supply the mathematical reference and gradient baseline.
- [Per-seed upstream records](../../results/extensions/diagnostic/lucidrains). Each record includes the original loss scalars, the curvature guard, parameter-gradient reference residuals, the four fitted output-gradient coefficients when identifiable, and the source version hashes.

## Reproduction

The standard-library summary checks the seed/version matrix, baseline source digests and the center computed from all archived scalar values. With Python on the path, run from the repository root:

~~~sh
python phase2/extensions/diagnostic/summarize.py phase2/results/extensions/diagnostic/lucidrains
~~~

For a fresh upstream run, follow the [E2 setup guide](../../e2/README.md) to prepare the pinned sources, dependencies and CIFAR-10 cache. Running the following commands requires a new output directory and uses the CPU:

~~~sh
python phase2/extensions/diagnostic/upstream.py --out .local/reproduction/scalar-offset
python phase2/extensions/diagnostic/summarize.py .local/reproduction/scalar-offset
python -m pytest -q phase2/extensions/diagnostic/test_estimator.py
~~~

Five versions reuse the published E2 source copies. The two additional signed biases replace only the pinned clean code's noise-target assignment in ephemeral source copies. The runner verifies the base source and imported file identity, and records the modified source digest. The seven-version study is labeled because its existing catalog is public to the evaluator. The independent anonymous challenge measures masked estimates.
