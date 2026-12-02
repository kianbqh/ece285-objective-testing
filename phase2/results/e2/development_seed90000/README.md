# E2 adapter development probes

These seven local probes exercised the adapters at seed 90000 during development. The [formal matrix](../external_20261123/audited_table.md) contains its own observations for these settings across ten seeds. Keep the seven development records separate when counting coverage. Their metadata predates the formal run manifests.

| Library | Conditions | Records |
| --- | --- | ---: |
| Pythae | [Clean targets with MSE and BCE reconstruction](pythae_clean.jsonl) | 2 |
| lucidrains | [Clean epsilon-prediction target](lucidrains_clean.jsonl) | 1 |
| lucidrains | [Clean-image target, pixel sum, uniform target offset and detached prediction](lucidrains_mutations.jsonl) | 4 |

Each JSONL line preserves the original measurements and verdicts. The archive expresses the original `library_path` relative to the repository root.
