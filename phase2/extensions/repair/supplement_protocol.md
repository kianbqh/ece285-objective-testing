# Controlled numerical-feedback cohort

The public execution check returned a finite scalar and usable gradients for one of the 12 original model responses. This leaves one natural case for comparing the content of numerical feedback. Before asking the model to revise any controlled programs, we fixed six runnable synthetic starting programs in [controlled.py](controlled.py).

| Specification | Deliberate deviation in the starting program |
|---|---|
| V1 | Omits the posterior KL term. |
| V2 | Averages squared pixel errors within each image. |
| V3 | Multiplies each KL by the batch mean weight. |
| D1 | Divides the weighted error sum by the sum of weights. |
| D2 | Uses the noise as its prediction target. |
| D3 | Uses a plus sign before the clean-image term in the velocity target. |

All six programs must run on the original public fixture, produce a finite scalar, fail the reference check, and return a numerical term diagnostic. The same task and code text start three isolated conversations. Repair sampling seed 2702 applies to all arms; the identifier suffix 2701 identifies the source fixture. The model, sampling settings, maximum output length, feedback calculations, prompt template and independent grader are the same as in the original cohort. Candidate code includes no category labels, expected edits or teacher solution. Eighteen revisions are planned. The six initial programs are stored with provenance `controlled_fixture` and have no model call.

Report fixes among six planted errors for each arm, paired gains and losses by original program, and output/interface failures. Keep these counts separate from the 12 naturally generated programs. The six incorrect starting programs provide no initially correct case for estimating regression.
