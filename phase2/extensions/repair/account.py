"""Account for generator usage across cohorts without pooling their repair outcomes."""
import json

from design import OUT


if __name__ == "__main__":
    rows = []
    cohorts = []
    for name, path in (("natural", OUT), ("controlled", OUT / "controlled")):
        manifest = json.loads((path / "submissions.json").read_text(encoding="utf-8"))
        calls = [r for r in manifest["records"] if "output_tokens" in r]
        if len(calls) != manifest["model_calls"]:
            raise ValueError(f"Expected {manifest['model_calls']} calls in {name}")
        rows.extend(calls)
        cohorts.append(dict(cohort=name, model_calls=len(calls), supplied_fixtures=len(manifest["records"])-len(calls)))
    stats = dict(cohorts=cohorts, model_calls=len(rows), input_tokens=sum(r["input_tokens"] for r in rows),
                 output_tokens=sum(r["output_tokens"] for r in rows), summed_generation_seconds=sum(r["seconds"] for r in rows),
                 ended_at_cap=sum(r["output_tokens"] == 384 and not r["ended_with_eos"] for r in rows),
                 max_output_tokens=384)
    text = json.dumps(stats, indent=2) + "\n"
    (OUT / "call_accounting.json").write_text(text, encoding="utf-8")
    print(text)
