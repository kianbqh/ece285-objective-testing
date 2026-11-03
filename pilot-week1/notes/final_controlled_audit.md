# Formal controlled GPU pilot: read-only result audit

Audited on 2026-10-21. Run: `results/controlled_20261021`.
This audit reaggregated the original JSONL without importing the runner or its
summary function, read the executed source files, checked their hashes against
the run manifest, and recomputed training summary statistics. No GPU work,
training, code changes, or reruns were performed. Only this note was written.

The auditing agent previously authored the mathematical baseline. This is a
separate aggregation/review pass, not a blinded external replication or an
independent human study.

## Verdict

The saved controlled summary agrees with the raw records. The formal GPU pilot
demonstrates that the two frozen necessary-condition contracts can detect some
deliberately planted objective errors that directional gradcheck misses. It does
**not** establish an advantage over the direct mathematical unit-test baseline:
the latter detects every planted incorrect case in this corpus.

## Completeness and counts

- Expected Cartesian product: 2 families x 8 variants x 2 implementations x
  3 seeds = 96 evaluations. All 96 unique tuples are present; no duplicate,
  missing, extra, errored, or inconclusive evaluation exists.
- The 16 family/variant pairs contain 8 correct and 8 incorrect semantic cases.
  Repeated seeds and the two same-session implementations do not turn these
  into 96 independent errors or establish external implementation transfer.
- Every case has the same method outcome across its six implementation/seed
  probes. The JSONL-derived method counts match `controlled_summary.json`.

| Method | Incorrect case types detected / 8 | Incorrect probe rows detected / 48 | Correct case types rejected / 8 | Correct probe rows rejected / 48 |
|---|---:|---:|---:|---:|
| Ordinary finite-loss/gradient-health check | 1 | 6 | 0 | 0 |
| Eight-direction numerical gradcheck | 2 | 12 | 0 | 0 |
| Frozen intervention contracts | 4 | 24 | 0 | 0 |
| Direct mathematical loss/gradient baseline | 8 | 48 | 0 | 0 |

Detected incorrect types:

- Ordinary: DDPM `detach_pred`.
- Directional gradcheck: VAE `detach_recon`, DDPM `detach_pred`.
- Contracts: VAE `beta_all`; DDPM `target_x0`, `reduction_sum`, `detach_pred`.
- Mathematical baseline: all eight planted errors.

Six incorrect types pass directional gradcheck. Contracts detect three of these:
VAE `beta_all`, DDPM `target_x0`, and DDPM `reduction_sum`. The union of gradcheck
and contracts detects 5/8 incorrect types and still misses VAE `kl_omitted`, VAE
`kl_sign`, and DDPM `target_bias`. Contracts add zero detected types beyond the
mathematical baseline in this corpus.

The VAE `detach_recon` contract passes vacuously in all six probes, with
`vacuous_zero_response=true`. This flag was correctly not reclassified as a
contract failure. Absence of beta dependence is only a necessary condition.
For DDPM, the constant target bias disappears in the gradient difference, so
the observed miss is consistent with the relation's mathematical limitation.

Zero observed false positives means zero among these eight designed correct
variants. It is not an estimated universal zero false-positive rate; repeated
probes should not be used as independent Bernoulli trials for a confidence claim.

## Preregistration and source integrity

The manifest reports torch `2.6.0+cu124`, NVIDIA GeForce RTX 3080, start time
`2026-10-21T07:40:53Z`; `COMPLETED.json` reports `2026-10-21T07:41:07Z`.
The manifest's initial `status: running` is not subsequently updated, so the
completion marker plus complete records, rather than that initial field alone,
establish completion.

At the first audit, all 11 files listed in `source_sha256` matched their then-current SHA-256, including
`runner.py`, `contracts.py`, `math_baselines.py`, both model files, and the amended
preregistration. A later, documented external-adapter change is recorded in the
addendum below; the original comparison is a timestamped audit observation, not
a claim that every file will remain unchanged forever. Extra source files
appearing in the manifest do not prove their
separate experiments ran; this audit covers the controlled and training records
in this run directory only.

The initial and amended preregistrations differ only in the baseline description
and the added engineering-amendment record. The model families, cases, seeds,
two primary contracts, tolerances, and training scope are unchanged.

The amendment explains that torch fast-mode mismatch diagnostics can perform a
costly full-coordinate numerical Jacobian. The run uses official gradcheck with
`fast_mode=False` on eight fixed dense Rademacher directions over active model
parameters. It is directional gradcheck, not an exhaustive parameter Jacobian.
Every active parameter enters each direction, but an error can still evade the
tested directional subspace. Independent seeds are recorded for these directions
and the DDPM intervention. CPU functionality checks occurred before the formal
GPU run and are acknowledged in the amendment.

Audit fingerprints:

| Artifact | SHA-256 |
|---|---|
| Initial preregistration | `d547282ae9562e4f3c80938e55826eacfe2fa08d561c07529c82860608bcb90e` |
| Amended preregistration | `1d506e4e05d2d3f9a8026f4f57c391ac153f03e39234f1f2120189f860d5107d` |
| Raw controlled JSONL | `891886297a97a6f175adac9a3c074a27c5726c7ae9cff93db780dcf5940cc931` |
| Controlled summary | `197cd3402b5a547c5765f2cd43a1f2851c759333e15de84a693a382cefe36bd9` |
| Training JSON | `1b8e8a8ed523324a868facc8fe21d052c052bdcec559a078b0be42d25caba563` |

The DDPM comparison uses independently constructed declared timestep weights
and a log-cumulative-product schedule in the contract. The maximum logged actual
input-preservation residual is approximately `5.11e-15`, below its `1e-8` gate.
This verifies the implemented paired-input condition for these probes, not all
timesteps or arbitrary diffusion parameterizations.

## Timing and memory interpretation

The formal runner fixes the earlier timing-boundary issue: its mathematical
baseline timer contains a fresh candidate forward, reference-loss construction,
and loss/gradient comparison. Ordinary checks also include their own forward;
contracts execute their own calls. The timers synchronize CUDA before and after.

Descriptive median milliseconds across this mixed set of 48 probes per family:

| Method | VAE median ms | DDPM median ms |
|---|---:|---:|
| Ordinary | 4.129 | 11.155 |
| Directional gradcheck | 24.189 | 64.613 |
| Mathematical baseline | 6.859 | 21.033 |
| Contracts | 3.283 | 20.111 |

These are implementation-level measurements on tiny models, not a matched
coverage efficiency study. Methods check different properties and parameter
groups, run in a fixed order, and have different host synchronization/reporting
overheads. In particular, the VAE contract only examines decoder gradients.
Do not claim contracts are more efficient verification merely because their
VAE median is lower while their error coverage is also lower. No human
development or adaptation cost was measured.

`peak_allocated_bytes` is reset once per case and covers all methods together;
it is not per-method GPU memory or total device usage. Logged controlled peaks
range from 74,968,064 to 92,936,704 bytes. These figures do not establish memory
requirements for large production models.

## Training evidence

The training artifact has exactly two entries: canonical implementation A for
VAE and DDPM, one seed each (`20261021`), batch size 32, first 1,024 training
examples, 200 optimizer steps each. Each entry contains exactly 200 finite loss
values and 200 positive step durations. Recomputed first/last-20 means, median
step time after step 20, and duration sums agree with the saved statistics.

| Model | First-20 mean training loss | Last-20 mean training loss | Median step after 20 |
|---|---:|---:|---:|
| VAE | 517.990 | 196.881 | 1.883 ms |
| DDPM | 0.8671 | 0.1555 | 5.719 ms |

This supports short optimization/throughput functionality for the canonical
models. It does not establish convergence, held-out likelihood, generated-image
quality, generalization, or the downstream effect of any planted bug. Faulty
models were not trained in this artifact. Controls use float64; source inspection
indicates the short training loop uses default float32, so their timings are
not directly interchangeable.

The logged sum of synchronized step durations excludes dataset download,
environment setup, full process startup, and other surrounding work. The
controlled run's roughly 14-second timestamp interval likewise excludes prior
setup and separate coder or external-repository experiments.

The separately saved CIFAR mirror inventory identifies `uoft-cs/cifar10` train
revision `0b2714987fa478483af9968de7c934580d0bb9a2`, the source parquet hash, and a
2,048-image pilot conversion; only its first 1,024 entries enter this short
training loop. This audit did not re-download or re-decode the dataset. Dataset
inventory is separate from the run's source-only hash manifest.

## Material reporting limits

1. Report 8 planted error types and 8 correct variants, not 96 independent bugs.
2. Preserve known misses and vacuous passes; do not retrofit new contracts into
   this run's claims.
3. Do not describe the mathematical baseline as a full trusted training system.
   It receives the declared objective and candidate model outputs and verifies
   the local loss/gradient computation.
4. Both implementations share the same-session candidate-objective helpers.
   Results do not show blind transfer to independent natural code.
5. The controlled artifact contains no natural coder sampling evidence. Any
   coder or external-repository evidence must be reported separately with its
   own denominator, prompts, outputs, and provenance.
6. The honest current conclusion is feasibility plus a negative comparison:
   contracts find some gradcheck-passing errors but show no added coverage over
   a strong direct mathematical baseline on this controlled corpus.

## Addendum: external adaptation retry and unchanged coder outputs

This addendum reads the external GPU records, the current adapter source,
`coder_pilot.py`, `evaluate_coder.py`, all four locked requests/responses, the
source-only review, and the eight saved evaluation rows. No generated function,
GPU check, or training job was executed by this audit.

### External VAE adaptation and the preserved initial failure

The first external CUDA result, `results/external_vae_gpu_initial.json`, remains
byte-for-byte identical to `results/external_vae_gpu.json`. Its overall
`passed=false` is preserved. The shared mathematical contract already passed
nonvacuously, but the stricter auxiliary check requiring identical forward
outputs failed. The initial record does not retain per-output residuals, so it
cannot identify the particular nondeterministic operator responsible.

The subsequent `results/external_vae_gpu_deterministic.json` records explicit
deterministic CUDA execution settings. Its overall result passes; all four
returned forward tensors are exactly equal, all output residuals are zero,
post-forward RNG hashes agree, and the decoder-gradient difference is zero.
The beta-connected and encoder-gradient-change positive controls also pass.

The important criteria remain unchanged: `torch.equal` for paired outputs,
atol `1e-7`, rtol `1e-5`, seed 285, float64, batch size 2, and beta values .2/1.3.
The shared `contracts.py` hash is identical in the initial and retry records:
`18d279ed5f83c42a09910b352b98db7daec03a0c91b1b07ba000b66ecb6caadf`.
No new successful seed or relaxed tolerance replaces the failed control.

The external source remains pinned to AntixK/PyTorch-VAE commit
`a6896b944c918dd7030e7d795a8c13e5c6345ec7`. All four local external-source/license
hashes match the deterministic record. The adapter selects the original
BaseVAE/BetaVAE class AST nodes, without rewriting their class bodies or loss.
This establishes one correct-model integration example using synthetic inputs,
not a blinded defect test, natural-bug benchmark, or additional error detection.
Both GPU records explicitly set `counts_toward_detection_advantage=false`.

At this addendum audit, `external_vae_check.py` is the **only** mismatch against
the earlier main-run source manifest. This is the expected later engineering
revision, and it does not invalidate the main controlled records or change their
contracts. Its current hash matches the retry's `adapter_script_sha256`:
`ced505fcf84cb0ba65f6a228530966363471d6d5c00543cb04bbfbb6deeb4b4b`.
The other ten manifest-listed files still match. Report the initial failed
output-control check and the deterministic retry together.

### Coder provenance and execution scope

The locked model is Qwen/Qwen2.5-Coder-1.5B-Instruct at revision
`2e1fd397ee46e1388853d2af2c993145b0f1098a`. Four requests use seeds 101–104,
temperature .4, top-p .95, max-new-tokens 1,000, and zero repair rounds.
The generator source writes the locked task list before model generation and
contains one generation call per task, with no detector-feedback loop.

All four request task/settings objects match `locked_tasks.json`; all response
text files match their response JSON strings. All four outputs ended with EOS
within the cap (162, 151, 116, and 180 output tokens). The saved evaluation
contains exactly eight unique task/batch pairs, four requests times B=4/B=1,
and its response-text hashes match the unchanged response text. The saved
fixture object matches `evaluation_fixtures.json`.

The generated artifacts are loss functions embedded into existing small models,
not complete model/training implementations. The evaluator uses the same
ordinary, directional-gradcheck, direct mathematical, and frozen contract
functions as the controlled pilot. Source inspection found no closure/argument
binding error affecting these eight rows. The target weights for C003 are
constructed independently of the generated function. Code-block extraction
does not alter the generated function body; the restricted AST loader is a
review aid for these four functions, not a general-purpose sandbox.

### Correct natural-sample denominators

The B=4 fixture yields the following exhaustive breakdown of the **four
generated outputs**, not eight independently generated samples:

| ID | Source/observed outcome at B=4 | Ordinary | Directional gradcheck | Mathematical baseline | Contract |
|---|---|---|---|---|---|
| C001 | Nonfinite Bernoulli loss | fail | fail | fail | fail |
| C002 | Finite but wrong objective | pass | pass | fail | pass |
| C003 | Weight-broadcast runtime error | error | error | error | error |
| C004 | Correct stated unweighted MSE | pass | pass | pass | pass |

Thus: 4 requests; 1 nonfinite output; 1 runtime-error output; 2 finite outputs.
Among those 2 finite outputs, 1 is semantically wrong and 1 is correct. The only
finite semantic-error sample is C002: the mathematical baseline detects it,
while directional gradcheck and the frozen contract do not. A positivity test
would also catch C002's negative BCE objective on this fixture, so this example
does not establish that elaborate checking is necessary.

C001's rejection is already explained by an ordinary nonfinite check; it is
not evidence of additional subtle semantic-error detection. C003's exceptions
must stay in the runtime-error denominator, rather than be presented as
successful semantic diagnoses by all four methods. The source review identifies
three globally defective functions and one correct function, but the two
nonfinite/runtime cases are distinct from finite silent errors.

For the secondary B=1 fixture, C001 remains nonfinite, C002 remains a finite
semantic error, and C003/C004 pass all checks. C003's single weight broadcasts
correctly at B=1, so passing that restricted input is expected. It does not show
that the function is correct for general B, nor create a second independent
natural sample. Other compatible shapes can produce a finite wrong weighting;
that is a source-derived observation, not an additional measured fixture here.

Both B=4 as primary and B=1 as secondary were selected **after generation** and
are expressly marked as such. This is a complete exploratory evaluation of four
fixed outputs, not a preregistered or blinded natural-code test. Its one small
coder, four handcrafted tasks, single output per task, and one model/input seed
do not estimate a general agent error rate or detector recall. The separate
source-only reviewer is a same-family AI agent, not human annotation; its note
states that it did not inspect detector results for labeling.

The evaluator's `execution` categorization converts a scalar loss to default
torch dtype for its finiteness check. In a future corpus, this could label a
finite float64 value outside float32 range as nonfinite. None of the observed
finite losses approaches that range, so this implementation caveat does not
affect the present four-output classification. No rerun or result alteration
is warranted for these records.

### Addendum fingerprints and conclusion

| Artifact | SHA-256 |
|---|---|
| Initial external CUDA result | `7931838415f6d298719a55b9b84fe1673e36de09fa794f0348e9ed1cf0069f5f` |
| Deterministic external CUDA result | `d93ca2c17d027769674036eb078610813c0e17b0d1cdeb8702e03930ac501653` |
| Coder locked tasks | `fd9dfc95654e30f4cf3a1b5742da3727faa1765e6738efe624650431fb2bd268` |
| Coder evaluation JSON | `494c6baa300f6efe440b7662993ff5347926bf5e69c9e2b3fbcbfa2e6766b3f0` |
| Evaluator source at audit | `903598246a73bffb87718962c419ff9c7898a050140db25a4996c0f8de585848` |

These supplementary records establish that the code-generation/evaluation
pipeline runs and that the beta-invariance contract can be connected to one
unchanged external correct VAE. They do not reverse the controlled result:
there is still no observed detection advantage over the direct mathematical
baseline. On the single observed finite natural semantic-error output, the
frozen contract misses the error.
