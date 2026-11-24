"""Reconcile the 48 archived calls and pin their raw response hashes before hidden grading."""
import argparse
import hashlib
import json
from pathlib import Path

from design import ARMS, OUT, REVISION, SEEDS, SETTINGS, TASKS, feedback_text, messages


def freeze(out, controlled=False):
    if controlled:
        from controlled import SEED
        seeds = (SEED,)
    else:
        seeds = SEEDS
    feedback = json.loads((out / "public_feedback.json").read_text(encoding="utf-8"))
    records = []
    for task in TASKS:
        for seed in seeds:
            uid = f"{task}-{seed}"
            initial = None
            for arm in ("initial", *ARMS):
                filename = f"{uid}-{arm}.json"
                data = json.loads((out / "calls" / filename).read_text(encoding="utf-8"))
                response = data["response"]
                digest = hashlib.sha256(response.encode("utf-8")).hexdigest()
                if controlled and arm == "initial":
                    if (data.get("origin") != "controlled_fixture" or data["response_sha256"] != digest
                            or data["program_id"] != uid or data["task"] != task or data["arm"] != arm):
                        raise ValueError(f"Invalid controlled starting fixture: {filename}")
                    initial = response
                    records.append(dict(program_id=uid, task=task, arm=arm, file=f"calls/{filename}",
                                        origin="controlled_fixture", response_sha256=digest))
                    continue
                if arm == "initial":
                    expected = messages(task)
                    initial = response
                else:
                    expected = messages(task, initial, feedback_text(feedback[uid], arm))
                checks = [
                    data["messages"] == expected, data["response_sha256"] == digest,
                    data["settings"] == SETTINGS, data["model_revision"] == REVISION,
                    data["sampling_seed"] == seed + int(arm != "initial"), data["task"] == task,
                    data["program_id"] == uid, data["arm"] == arm, data["seconds"] > 0,
                    data["input_tokens"] > 0, 0 < data["output_tokens"] <= SETTINGS["max_new_tokens"],
                ]
                if not all(checks):
                    raise ValueError(f"Integrity check failed: {filename}")
                records.append(dict(program_id=uid, task=task, arm=arm, file=f"calls/{filename}",
                                    response_sha256=digest, prompt_sha256=data["prompt_sha256"],
                                    input_tokens=data["input_tokens"], output_tokens=data["output_tokens"],
                                    seconds=data["seconds"], ended_with_eos=data["ended_with_eos"]))
    expected_files = {x["file"] for x in records}
    actual_files = {"calls/" + x.name for x in (out / "calls").glob("*.json")}
    if expected_files != actual_files:
        raise ValueError(f"Missing or unexpected records: {expected_files ^ actual_files}")
    expected_n = len(TASKS) * len(seeds) * (1 + len(ARMS))
    n_calls = expected_n - (len(TASKS) if controlled else 0)
    manifest = dict(model_revision=REVISION, seeds=seeds, arms=ARMS, planned=expected_n, completed=len(records),
                    cohort="controlled" if controlled else "natural", model_calls=n_calls, records=records)
    rendered = json.dumps(manifest, indent=2) + "\n"
    path = out / "submissions.json"
    if path.exists() and path.read_text(encoding="utf-8") != rendered:
        raise ValueError("Frozen submission manifest has changed")
    path.write_text(rendered, encoding="utf-8")
    print(f"Checked {len(records)} submissions and {n_calls} model calls. "
          f"Manifest SHA256 {hashlib.sha256(rendered.encode()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--controlled", action="store_true")
    args = parser.parse_args()
    freeze(args.out / "controlled" if args.controlled else args.out, args.controlled)
