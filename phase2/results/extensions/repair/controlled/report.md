# One-attempt objective repair on controlled synthetic programs

The hidden evaluation initially passed 0 of 6 controlled synthetic programs. All 6 original programs received each repair prompt. Each final decision aggregates the independent fixtures for one program.

| Feedback | Passed / 6 | Fixed among initially failing | Broke among initially passing | Generated tokens | Generation seconds |
|---|---:|---:|---:|---:|---:|
| initial | 0 | — | — | 0 | 0.0 |
| A | 0 | 0/6 | — | 945 | 63.3 |
| B | 0 | 0/6 | — | 1308 | 86.3 |
| C | 0 | 0/6 | — | 1621 | 109.7 |

A receives ordinary execution feedback. B also receives reference discrepancies. C additionally receives per-example term diagnostics. The model, original code and repair seed match across the three conversations. Times are summed generation wall times on the local RTX 3080. Another GPU experiment ran during part of the study.

Numerical feedback was available for 6/6 original programs. The other inputs received execution or output-interface messages. A dash marks an empty denominator or the initial condition.

## Paired outcomes

| Extra feedback versus simpler arm | Passed only with extra feedback | Passed only with simpler feedback | Ties |
|---|---|---|---:|
| B_vs_A | — | — | 6 |
| C_vs_A | — | — | 6 |
| C_vs_B | — | — | 6 |

## Every original program

| Program | Initial | A | B | C |
|---|---|---|---|---|
| V1-2701 | value | parse | parse | parse |
| V2-2701 | value | parse | parse | parse |
| V3-2701 | value | parse | parse | parse |
| D1-2701 | value | parse | parse | parse |
| D2-2701 | value | parse | parse | parse |
| D3-2701 | value | parse | parse | parse |

## Retrospective extraction sensitivity

Scoring a unique fenced function despite surrounding prose changed the number of parser failures from 18 to 3. The hidden pass counts after extraction were initial 0, A 0, B 0, C 0. The extracted-code grading recorded 16 value mismatches and 3 execution exceptions. At least one of the evaluator's unsupported operations occurred in 1 submission. These exceptions limit conclusions about unrestricted PyTorch execution. This sensitivity reused the same responses and did not change generation feedback.

A second retrospective policy selected a unique complete objective-function block, allowing other fenced text in the reply. Hidden passes were initial 0/6, A 0/6, B 0/6, C 1/6. The extraction rule was applied uniformly across all archived replies without regeneration. [Complete decisions](../../challenge/hidden_grades_controlled_unique_function.json)

The C response for D3 included a displayed formula and a separate Python function that restored the minus sign in the velocity target. That function passed the independent checks. Both strict scoring and extraction of a single fence rejected the reply's format. [Raw revision](calls/D3-2701-C.json)

## Two inspected revisions

In V2, averaging the reconstruction term over 40 pixels reduced its gradient to 0.025 times the expected magnitude. The posterior mean and log-variance gradients had scale 1 on all three public examples. C received those numbers. Its response discussed the KL formula and reproduced the original reconstruction mean and the original KL formula. The extracted function still failed the hidden value checks. [Initial program](calls/V2-2701-initial.json) · [C response with feedback](calls/V2-2701-C.json)

D2 requires prediction of the clean image. Its starting function used the sampled noise as target and the correct sum-of-weights denominator. In the extracted revisions, A kept the original code. B changed squared error to absolute error. C changed the denominator to the batch size. All three kept the wrong target. [Initial program](calls/D2-2701-initial.json) · [A](calls/D2-2701-A.json) · [B](calls/D2-2701-B.json) · [C](calls/D2-2701-C.json)

[Frozen submissions](submissions.json) · [Public fixture feedback](public_feedback.json) · [Independent hidden decisions](../../challenge/hidden_grades_controlled.json) · [Study design](../../../../extensions/repair/README.md)
