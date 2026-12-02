# One-attempt objective repair on naturally generated programs

The hidden evaluation initially passed 0 of 12 naturally generated programs. All 12 original programs received each repair prompt. Each final decision aggregates the independent fixtures for one program.

| Feedback | Passed / 12 | Fixed among initially failing | Broke among initially passing | Generated tokens | Generation seconds |
|---|---:|---:|---:|---:|---:|
| initial | 0 | — | — | 2463 | 196.7 |
| A | 0 | 0/12 | — | 2500 | 173.2 |
| B | 0 | 0/12 | — | 3084 | 215.7 |
| C | 0 | 0/12 | — | 3236 | 222.8 |

A receives ordinary execution feedback. B also receives reference discrepancies. C additionally receives per-example term diagnostics. The model, original code and repair seed match across the three conversations. Times are summed generation wall times on the local RTX 3080. Another GPU experiment ran during part of the study.

Numerical feedback was available for 1/12 original programs. The other inputs received execution or output-interface messages. A dash marks an empty denominator or the initial condition.

## Paired outcomes

| Extra feedback versus simpler arm | Passed only with extra feedback | Passed only with simpler feedback | Ties |
|---|---|---|---:|
| B_vs_A | — | — | 12 |
| C_vs_A | — | — | 12 |
| C_vs_B | — | — | 12 |

## Every original program

| Program | Initial | A | B | C |
|---|---|---|---|---|
| V1-701 | parse | parse | parse | parse |
| V1-1701 | parse | exception | exception | exception |
| V2-701 | exception | parse | parse | parse |
| V2-1701 | exception | parse | parse | parse |
| V3-701 | parse | parse | parse | parse |
| V3-1701 | exception | exception | parse | parse |
| D1-701 | parse | parse | parse | parse |
| D1-1701 | value | value | value | value |
| D2-701 | parse | parse | parse | parse |
| D2-1701 | exception | parse | parse | parse |
| D3-701 | parse | parse | parse | parse |
| D3-1701 | parse | parse | parse | parse |

## Retrospective extraction sensitivity

Scoring a unique fenced function despite surrounding prose changed the number of parser failures from 36 to 1. The hidden pass counts after extraction were initial 0, A 0, B 0, C 0. The extracted-code grading recorded 4 value mismatches and 43 execution exceptions. At least one of the evaluator's unsupported operations occurred in 33 submissions. These exceptions limit conclusions about unrestricted PyTorch execution. This sensitivity reused the same responses and did not change generation feedback.

A second retrospective policy selected a unique complete objective-function block, allowing other fenced text in the reply. Hidden passes were initial 0/12, A 0/12, B 0/12, C 0/12. The extraction rule was applied uniformly across all archived replies without regeneration. [Complete decisions](../challenge/hidden_grades_unique_function.json)

[Frozen submissions](submissions.json) · [Public fixture feedback](public_feedback.json) · [Independent hidden decisions](../challenge/hidden_grades.json) · [Study design](../../../extensions/repair/README.md)
