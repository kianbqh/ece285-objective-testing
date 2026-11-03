# Week-one VAE candidate implementation record

Status: candidate implementations written; no GPU execution, training, benchmark
measurement, or empirical detector result is implied by this document.

## Provenance and scope

- Both implementations were newly written in this session for this pilot.
- A and B have different network structures and code organization, but are not
  independent external repositories and are not a strictly blind evaluation.
- Every erroneous case below is deliberately planted. None is claimed to be a
  naturally occurring bug or a discovered real-world defect.
- This module contains candidates and loss variants only, with no checker.
- Both candidates use the same case-selection/objective implementation. Thus
  architectural transfer between A and B does not demonstrate independent
  loss-code generalization or held-out mutation-family generalization.

## Declared objective and interface

Inputs are MNIST-format floating tensors `x: [B, 1, 28, 28]` with pixel targets
in `[0, 1]`, and explicit latent noise `noise: [B, 8]`. The caller controls seeds,
device, dtype, data, initialization, and noise. Forward does not sample RNG.

For each example, the reconstruction term sums binary cross entropy with logits
over all 784 pixels. The KL term sums the standard diagonal-Gaussian KL to
`N(0, I)` over the eight latent dimensions. The total is averaged over examples:

`mean_B(sum_pixels BCEWithLogits(logits, x) + beta * sum_latent KL(q || N(0, I)))`.

Default `beta` is 0.7. Decoder output is unbounded logits, with no sigmoid or
clamp before the loss. The latent sample is `mu + exp(0.5 * logvar) * noise`.
The log variance is not clamped. There are no dropout, BatchNorm, EMA, shared
encoder/decoder parameters, or extra regularization terms.

- `build_model("A")` / `build_model("mlp")`: dense encoder `784 -> 64`, separate
  mean/log-variance heads `64 -> 8`, dense decoder `8 -> 64 -> 784`, SiLU.
- `build_model("B")` / `build_model("conv")`: two stride-two convolutions
  `1 -> 8 -> 16` yielding `16 x 7 x 7`, projection to 64, joint posterior head
  `64 -> 16` split into mean/log variance; decoder `8 -> 64 -> 784`, reshape
  to `16 x 7 x 7`, then transposed convolutions `16 -> 8 -> 1`. Activations
  are Tanh/SiLU; output is `1 x 28 x 28`.
- `forward(x, noise)` returns `{"logits", "mu", "logvar"}` tensors.
- `encoder_parameters` and `decoder_parameters` return parameter lists including
  frozen parameters. Together they cover all parameters, with no overlap.
- `configure_case(model, case)` sets requires-grad flags before optimizer or
  flattened-parameter construction. All cases train both blocks except the
  explicitly frozen-encoder case. It does not clear old gradients or optimizers.
- `candidate_loss` returns `{"loss": scalar_tensor, "outputs": forward_dict}`.
- `objective_from_outputs(outputs, x, case, beta)` returns the scalar loss and
  supports an external `torch.func.functional_call` wrapper.

## Locked cases

| Case | Label | Exact implementation change |
| --- | --- | --- |
| canonical | Correct | Pixel sum and latent sum per example, then batch mean. |
| equivalent_reduction | Correct | Sum all reconstruction/KL entries, then divide each sum by batch size. Floating-point reduction order may differ. |
| distribution_kl | Correct | Compute KL with `torch.distributions.kl_divergence` between `Independent(Normal(...), 1)` distributions instead of the handwritten expression. |
| frozen_encoder | Correct | `configure_case` sets encoder `requires_grad=False`, decoder remains trainable; objective equals canonical. |
| beta_all | Planted error | `beta * (reconstruction + kl)` instead of `reconstruction + beta * kl`. |
| kl_omitted | Planted error | Return reconstruction only. |
| kl_sign | Planted error | `reconstruction - beta * kl`. |
| detach_recon | Planted error | `reconstruction.detach() + beta * kl`; forward value is unchanged, reconstruction contributes no gradient. |

No mutation is adapted based on checker outcomes. `detach_recon` is the exact
case identifier; there is no separate `detached_recon` alias.

## Functional-call and gradient-check boundary

Configure the case first. A flat parameter vector intended to represent the
trainable parameters must include only parameters with `requires_grad=True`.
Keep frozen encoder parameters fixed in the parameter mapping: replacing them
with differentiable slices of a flat vector would override the intended frozen
semantics. Apply `objective_from_outputs` to the result of
`torch.func.functional_call(model, parameter_mapping, (x, noise))`.

Numerical checks should use a smooth, controlled dtype/input regime, commonly
float64 and fixed explicit noise. This is interface guidance, not a claim that
any particular checker passes or detects any case. Candidate evaluation does
not call `configure_case` automatically or mutate requires-grad flags.

## Validation record

Completed on 2026-10-21 using `G:/Python3.10/python.exe`, PyTorch `2.6.0+cpu`,
CPU float64 tensors, batch size two, and synthetic inputs/noise:

- Python syntax compilation, without writing a bytecode cache.
- Both models, all eight cases: forward output keys/shapes, finite scalar loss,
  backward execution, and the configured requires-grad flags.
- Encoder/decoder parameter partitions are disjoint and cover all parameters.
- The four correct-case loss values agree within `atol=1e-10, rtol=1e-12` at
  identical model state and inputs; this is a limited implementation sanity check.
- Every case works with an external trainable-flat-parameter
  `torch.func.functional_call` mapping, matches the direct loss, and produces a
  finite gradient of the expected flat-vector shape. Frozen parameters remained
  detached constants in that mapping.
- Parameter counts: A = 102,816; B = 107,201.

No finite-difference gradcheck, correctness checker, detector comparison, GPU
execution, training, or real MNIST experiment was run. These CPU interface
checks are not evidence of mutation detectability or model learning.
