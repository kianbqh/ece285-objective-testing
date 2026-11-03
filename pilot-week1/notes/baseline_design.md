# Independent mathematical baseline: week-one pilot

Started: 2026-10-21 07:27:37 UTC. This is an observed authoring-session timestamp,
not a human-effort or method-efficiency measurement.

## Scope and access

The baseline receives the same declared objective and tensor interfaces as the
intervention verifier. It has no dependency on candidate objectives, contracts,
or mutation labels. It directly evaluates the intended loss, then compares both
the scalar objective and parameter gradients. It is intentionally a strong
mathematical unit-test baseline. It is not a complete independently verified
training pipeline and must not be described as one.

The pilot's cases are manually constructed. Implementations in this pilot share
an authoring context; the run does not establish blind transfer to independent
repositories, natural agent error prevalence, or human time savings.

## Independent calculation route

- VAE: Bernoulli log probabilities via `logsigmoid`; pixel dimensions are summed
  for each sample. An analytic diagonal-Gaussian KL is summed over latent
  dimensions. The total is `mean(reconstruction + beta * KL)`.
- DDPM: square the epsilon-prediction error, average nonbatch dimensions, multiply
  the already-selected per-sample timestep weights, then average the batch.
  Do not divide by `sum(weights)`. The `t` argument identifies the samples and is
  shape-checked; it does not cause a second schedule lookup.
- Weights may be scalar, `[B]`, or `[B, 1, ...]`. Normalize their shape to `[B]`
  before multiplication so a `[B, 1] * [B]` operation cannot silently form `[B, B]`.
- All operations preserve autograd and support float64. Both implementations
  must receive the same outputs, targets, sampled randomness, and weights.

## Gradient comparison

Frozen parameters are excluded and tied parameters deduplicated. For active
parameters, unused gradients are interpreted as mathematical zero. A candidate
that disconnects a nonzero reference gradient therefore fails. A check with no
active parameters, or a reference loss that has no dependency on any active
parameter, is inconclusive rather than a pass. A legitimate zero gradient at a
stationary point is distinct from an absent autograd dependency.

Loss and every gradient element must satisfy `abs(candidate-reference) <= atol +
rtol * abs(reference)`, with finite values. Absolute residuals, individual
parameter results, unused-parameter counts and the final status are returned.
`torch.autograd.grad` is used without accumulating `.grad`; graphs are retained
for reuse by the runner. Defaults are for double-precision toy checks and should
not be applied unchanged to mixed-precision training.

## Evidence boundary

Passing this baseline validates the supplied loss computation and its local
gradients. It does not validate data preprocessing upstream of the supplied
tensors, optimizer updates, scheduler state, checkpoint handling, or whether
the runner supplied the correct target and timestep weights. The runner must
construct reference inputs independently of buggy candidate target/weight
selection to test those errors.

No training, GPU experiment, or performance conclusion is provided by these
files. A small CPU smoke check is appropriate once the shared Python environment
is available; it should include a true match, a wrong objective, frozen/unused
parameters, and the no-active-parameter edge case.

## Executed CPU verification

At 2026-10-21 07:30:35 UTC, the baseline authoring pass and a CPU-only smoke
check were complete. The Python environment resolved `torch 2.6.0+cpu` at that
time; the parallel environment setup may subsequently replace it. The check
used float64 tensors and an independent BCEWithLogits candidate calculation.
It passed the correct VAE and weighted DDPM objectives, rejected beta applied to
the whole VAE loss, rejected a same-valued detached candidate on gradients,
accepted a correct loss with unused/frozen parameters, and returned inconclusive
for no-active/reference-disconnected checks. Output:

`BASELINE_CPU_SMOKE_OK: correct VAE/DDPM, wrong beta, detached gradient, frozen/unused and inconclusive cases`

This is a functionality witness only. The roughly three-minute wall-clock
interval includes agent authoring and environment inspection, does not measure
human labor, and supports no efficiency comparison with another method.
