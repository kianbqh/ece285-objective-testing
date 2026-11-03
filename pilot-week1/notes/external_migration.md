# External BetaVAE integration demonstration

## Origin and preservation

The upstream author repository is https://github.com/AntixK/PyTorch-VAE, pinned
at commit `a6896b944c918dd7030e7d795a8c13e5c6345ec7`. Four files were downloaded
directly from the corresponding raw GitHub commit URLs: `models/beta_vae.py`,
`models/base.py`, `models/types_.py`, and `LICENSE.md`. Original downloaded bytes
are preserved under `sources/external_vae`; `manifest.json` records the URL and
SHA-256 of every file. The adapter also hardcodes the expected hashes and refuses
to load altered source files. It performs no automatic network access.

The AST loader executes the original `BaseVAE` and `BetaVAE` class nodes without
changing their bodies, bases, forward pass, sampling, decode, or loss methods.
It supplies the original typing aliases and normal torch/abc dependencies while
avoiding the repository's broad `models/__init__.py` imports. BaseVAE's constructor
only calls nn.Module's constructor; its remaining methods are placeholders.
Nevertheless the original BaseVAE class is retained rather than replaced.

## Natural beta intervention and configuration boundary

The original H loss branch is reconstruction MSE plus
`self.beta * kld_weight * kld_loss`. The adapter sets `loss_type='H'` and supplies
the documented `M_N=1.0`, so changing beta naturally changes only the KL weight.
The original default B branch uses gamma/capacity instead and is deliberately not
used. No target or loss expression is rewritten.

The requested all-small hidden dimensions `[8,16,16,16,16]` are not naturally
compatible with this implementation: original `decode()` hardcodes
`view(-1,512,2,2)`. To keep the source intact, the adapter uses the smallest
requested prefix with the required final width: `[8,16,16,16,512]`, latent size 4,
3 input channels, and input size 64x64. This is an explicit configuration
adaptation, not evidence of support for arbitrary hidden dimensions.

## Check and controls

At a fixed parameter state and one fixed synthetic batch, compare beta 0.2 and
1.3. Restore CPU and, when explicitly requested, CUDA RNG state before each
original forward pass to reuse identical reparameterization noise. Model state
is restored too; eval mode freezes upstream BatchNorm running statistics. No
optimizer step is taken. Decoder parameters include **all** parameters below
`decoder_input`, `decoder`, and `final_layer`, including normalization affine
parameters. The encoder and its mu/log-variance heads are the complementary
parameter partition.

For this architecture the KL term has no dependency on decoder parameters.
Consequently the instantaneous decoder gradient should be invariant to beta,
while the encoder gradient should change. Positive controls verify that paired
forward outputs are identical, the loss difference equals `(1.3-0.2)*KL` from the
original returned loss dictionary, and encoder gradients change. This does not
claim that decoder weights remain invariant over training, because beta changes
encoder updates and later latent inputs.

When the parent pilot's `contracts.py` is present, the script calls its unchanged
`vae_beta_invariance` function with a callback that restores state/RNG and calls
the original external loss. The source hash and full result of the shared
contract are included in the output. The standalone comparison and positive
controls are also retained. If the shared module is absent, the output explicitly
labels the standalone fallback. Every result marks this as an external-source
**adaptation demonstration**, not an independently blind test, defect-detection
comparison, or detection-advantage evidence. Inputs are synthetic uniform images
in [-1,1], not a real image dataset.

## Running

From `pilot-week1`, with the prepared PyTorch interpreter:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'G:/Python3.10/python.exe' external_vae_check.py --device cpu --dtype float64
```

An optional `--output PATH` writes the complete provenance and numerical result.
CUDA execution is supported but has not been performed by this implementation
task. No dependency is installed by the script.

## Observed CPU smoke result

Recorded in `sources/external_vae/cpu_smoke.json`, UTC
`2026-10-21T07:36:10.363225+00:00`, using `G:/Python3.10/python.exe` with
PyTorch `2.6.0+cpu`, float64, batch size 2, seed 285. The model has 188,515
parameters; the complete decoder partition contains 90,715 parameters.

- Paired forward outputs: exactly identical.
- Decoder gradient L2 norm: 0.1344855366692646 (nonzero, avoiding a vacuous check).
- Decoder gradient maximum absolute difference and L2 difference: both 0.
- Encoder gradient L2 difference: 0.11688612585836007.
- Original loss difference: 0.0015913011951815825; expected beta-scaled original
  KL difference: 0.0015913011951816105.
- All finite and both positive controls passed, with atol 1e-10 / rtol 1e-8.

The shared-contract integration was then run at UTC
`2026-10-21T07:37:22.994195+00:00`, recorded separately in
`sources/external_vae/cpu_shared_contract.json`. The unchanged
`contracts.py::vae_beta_invariance` passed, with absolute gradient L2 difference
0, tolerance `1.444855366692646e-9`, and `vacuous_zero_response=false`.
The recorded shared-contract SHA-256 is
`4d1798f8814a1f5e619c6081060e1dfd1ef97eff34f0659b95d52aedead77c31`.

These checks are not a training run, real-dataset evaluation, CUDA validation,
independent checker comparison, or blinded external study.

## Engineering amendment: CUDA determinism (2026-10-21)

The root agent's first CUDA run, UTC `2026-10-21T07:44:57.505521+00:00`, is
preserved byte-for-byte as `results/external_vae_gpu_initial.json`, SHA-256
`7931838415f6d298719a55b9b84fe1673e36de09fa794f0348e9ed1cf0069f5f`.
Its original `passed=false` remains part of the record. The mathematical shared
contract passed nonvacuously, while the separate exact-forward-output control
failed. Standalone decoder gradient L2 difference was
`2.349313983106901e-18`; the shared contract reported
`1.936720428896513e-18`. This run used the root's existing atol `1e-7` and rtol
`1e-5`; the amendment changes neither these values nor the script's defaults.

Inspection found that the adapter restored RNG/model state but had not requested
deterministic CUDA kernels. RNG replay alone does not guarantee kernel
determinism. This is consistent with the very small observed discrepancies, but
the original JSON did not retain per-output residuals or execution settings, so
a specific nondeterministic operator has **not** been identified. The diagnosis
is an execution-control omission, not a demonstrated beta dependency of the
decoder. See the matching [PyTorch 2.6 reproducibility documentation](https://docs.pytorch.org/docs/2.6/notes/randomness.html).

The engineering revision `cuda_determinism_and_output_residuals_2026-10-21`:

- Sets the default `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing torch;
  accepts an existing supported `:16:8` configuration and rejects unsupported
  values for CUDA. Use a fresh process so this precedes CUDA initialization.
- Requests deterministic algorithms with errors, not warnings, for unsupported
  nondeterministic operations; disables cuDNN benchmarking and TF32, and enables
  cuDNN deterministic mode. Backend settings are restored when the function exits.
- Records each output's exact-equality result, maximum/L2 residual, differing
  element count, post-forward RNG-state hashes, runtime settings, and script hash.
- Retains the original `torch.equal` criterion in the overall pass decision. No
  tolerance relaxation, new passing seed, output replacement, loss rewrite, or
  frozen-contract/source modification is used.

No GPU execution is performed as part of this amendment. After the root's other
GPU job finishes, run once in a fresh process with the original GPU-run settings:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& '.venv/Scripts/python.exe' external_vae_check.py --device cuda --dtype float64 --batch-size 2 --seed 285 --atol 1e-7 --rtol 1e-5 --output results/external_vae_gpu_deterministic.json
```

The rerun is an execution-determinism check and must be reported alongside the
preserved initial failure, regardless of outcome. It does not add a new
scientific condition or defect-detection sample.

CPU regression smoke after the amendment passed on the original seed 285,
float64, batch size 2, using the original GPU-run tolerance arguments. All four
forward-output residuals were exactly zero, post-forward RNG hashes agreed, and
the shared contract passed nonvacuously. The smoke also confirmed that the
function restores the caller's deterministic-algorithm setting. This CPU check
does not establish that the pending CUDA rerun will pass.
