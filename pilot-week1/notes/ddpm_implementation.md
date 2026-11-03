# DDPM candidate implementation

Both implementations were written during this pilot. They provide a change of
code organization and model structure, not independent external repositories,
independent authorship, a blind implementation, or evidence of external transfer.
This file records implementation facts; no experiment result is implied.

## Interface and data

- `build_model("A" | "B")` returns an unplaced PyTorch module. The caller controls
  the initialization seed, device, and dtype.
- `forward(xt, t)` consumes `[B, 3, 32, 32]` images and integer times `[B]` in
  `[0, 999]`, and returns a tensor with the image shape.
- Clean `x` must be scaled to `[-1, 1]`. Caller-supplied `noise` has the same shape.
  No loss function draws noise, samples timesteps, or changes RNG state.
- Both models use smooth SiLU activations and per-example GroupNorm. Neither
  uses BatchNorm nor Dropout, so splitting a batch does not introduce a batch
  statistics or stochastic-mask discrepancy.
- A is a small U-Net with widths 8 and 16 at resolutions 32 and 16, sinusoidal
  timestep features, additive time conditioning, and a concatenated skip path.
- B is a width-12 full-resolution residual denoiser with dilation 1/2/4 and FiLM
  time conditioning. It is deliberately not described as a second U-Net.

## Schedule and declared objective

`schedule(t, dtype, device)` independently constructs 1000 linearly spaced beta
values from `1e-4` through `0.02`, then computes `alpha_bar = cumprod(1-beta)`.
It returns `a = sqrt(alpha_bar[t])` and `s = sqrt(1-alpha_bar[t])`, each shaped
`[B,1,1,1]`. Thus timestep zero already includes the first nonzero beta.
`candidate_loss` computes `xt = a*x + s*noise`.

The declared target is epsilon (`noise`). Squared error is averaged over each
image's channel/spatial dimensions, multiplied by the declared example weight,
then averaged over the batch. The denominator is batch size, not the sum of
weights. `declared_weights` returns a `[B]` vector: `0.5 + t/999` only for
`weighted_mse`, otherwise all ones.

`objective_from_prediction(pred, x, noise, t, case)` returns the scalar Tensor
objective, without invoking a model. This supports functional parameter
evaluation and finite-difference/autograd checks in the caller's harness.
`configure_case` validates the case and returns the original model unchanged.

## Fixed cases

| Case | Implementation | Intended contract status |
| --- | --- | --- |
| canonical | Mean pixels, then mean batch of epsilon squared error | Correct |
| equivalent_reduction | One mean over all squared-error elements | Correct |
| weighted_mse | Declared `0.5+t/999` weights on per-image epsilon MSE | Correct |
| microbatch_equivalent | Two separate forward calls for batches larger than one; sum slice losses weighted by slice size | Correct |
| target_x0 | Clean image replaces epsilon target | Incorrect |
| reduction_sum | Sum pixels, then mean batch; factor 3072 for CIFAR-10 | Incorrect |
| target_bias | Epsilon target shifted by fixed `+0.1` | Incorrect; intentionally not guaranteed detectable by a structural-only contract |
| detach_pred | Loss uses detached predictions plus `0*pred.sum()` | Incorrect; numerical loss changes under perturbation, but autograd yields zero model gradients |

No case is adjusted according to checker outcomes. The caller receives
`loss`, `prediction`, `xt`, and `t_used`. For `detach_pred`, `prediction` still
contains the original model output; only the loss branch detaches it. For a
batch of one, microbatch evaluation necessarily consists of one forward call.

## Verification boundary

The module contains no checker and runs no training or GPU work. CPU-only smoke
validation, if executed, establishes interface behavior and gradient connectivity,
not detection performance, correctness of an external checker, or training quality.

CPU smoke validation completed with `G:/Python3.10/python.exe`: syntax compilation,
all eight cases on both models, output shape and finite scalar loss, and gradient
connectivity. On a double-precision batch of three (times 0/499/999), canonical,
equivalent-reduction, and genuinely split microbatch calculations agreed in value
and parameter gradients (gradient tolerances: rtol 1e-9, atol 1e-11). The detached
case produced exactly zero parameter gradients. A has 11,707 trainable parameters;
B has 10,503. This smoke check did not test finite-difference checker detection,
training, or CUDA compatibility. No dependency installation was performed.
