# Does diagnostic feedback help repair training objectives?

Six published objective specifications cover three VAE reconstruction or regularization reductions and three diffusion prediction targets. The code model generates two candidate implementations per specification. Each candidate starts three separate repair conversations with the same model, specification, original response, output budget and repair seed. No outputs are selected or rejected before repair.

| Arm | Observable feedback on the original candidate |
|---|---|
| A | Public fixture execution, scalar loss and connected gradient groups, or the execution error. |
| B | A plus a reference verdict, absolute loss discrepancy and combined relative gradient discrepancy. |
| C | B plus per-example observed-to-reference gradient projections and orthogonal residuals by tensor group. |

The sole public fixture has batch size 3, image shape 2 × 4 × 5, VAE latent size 4 and unequal positive weights. An initial program that cannot be evaluated receives the same execution error in each arm; the reference and diagnostics are explicitly unavailable. A disconnected group is represented as a zero gradient in the reference comparison. The model can return an unchanged correct implementation.

The independent grader evaluates frozen submissions after all model calls. The experimental unit is one original program (12 total, grouped into six tasks). Report fixes among initially incorrect programs and regressions among initially correct ones. The comparisons use a local Qwen2.5-Coder-1.5B-Instruct snapshot. This study measures repair under one bounded feedback attempt.

## Reproduction

The [task descriptions and generation settings](design.py) fix model revision, seeds, temperature, top-p, top-k and the 384-new-token budget. The executable uses the existing offline snapshot under `pilot-week1/cache/huggingface`, an NVIDIA CUDA device, PyTorch and Transformers. `PYTHONDONTWRITEBYTECODE=1` is optional. Run from the repository root. Use a fresh output directory for an independent rerun.

```sh
python phase2/extensions/repair/generate.py initial --out RUN
python phase2/extensions/repair/public_check.py --out RUN
python phase2/extensions/repair/generate.py repair --out RUN
python phase2/extensions/repair/freeze.py --out RUN
```

Each model call stores its complete conversation, raw response, chat-template prompt digest, response digest, token counts, elapsed generation time, device and model revision. Existing calls can be resumed under the same configuration. The freeze step matches all prompts to their specified arm, verifies the hashes and checks that the complete 48-call manifest is present.

The [tensor-expression interpreter](safe_program.py) accepts a single straight-line function with the declared signature and a bounded set of PyTorch operations. It interprets reviewed expression types directly and never calls Python `exec` on generated source. A valid Python idiom outside this interface produces an evaluator limitation. Read raw outputs when interpreting execution failures. Hidden checks use the same frozen interface and independently defined data and target computations.

The [separately registered controlled cohort](supplement_protocol.md) supplies six runnable, semantically incorrect programs. Run `python phase2/extensions/repair/controlled.py` to prepare them in the default results location. Generate corrections with `python phase2/extensions/repair/generate.py repair --controlled` and reconcile their 18 model calls and six supplied starting programs with `python phase2/extensions/repair/freeze.py --controlled`.

## Recorded outcomes

| Acceptance policy | Natural A / B / C, 12 per arm | Controlled A / B / C, 6 per arm |
|---|---|---|
| Strict output contract | 0 / 0 / 0 | 0 / 0 / 0 |
| Retrospective, allow surrounding prose and one fence | 0 / 0 / 0 | 0 / 0 / 0 |
| Retrospective, extract a unique complete objective-function block | 0 / 0 / 0 | 0 / 0 / 1 |

The extracted successful repair was D3's velocity-target sign. Its C reply included a displayed formula and a separate, correct Python function. All six supplied initial programs produced numerical diagnostics. Only one natural initial program did, and none passed hidden grading before revision, so a regression rate could not be estimated. The [natural program report](../../results/extensions/repair/report.md) and [controlled program report](../../results/extensions/repair/controlled/report.md) include every paired outcome and the exact scoring-policy differences.

The [call accounting](../../results/extensions/repair/call_accounting.json) verifies 48 natural and 18 controlled model calls, 27,730 input tokens and 15,157 output tokens. Eight outputs reached the 384-token cap. Summed inference wall time was 1,067.7 seconds on the RTX 3080 with concurrent sampling during part of the run. Run `python phase2/extensions/repair/account.py` to regenerate the accounting from both manifests. Seven focused checks exercise the interpreter, public numerical comparison and nested feedback.
