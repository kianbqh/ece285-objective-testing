"""Summarize hidden paired decisions and original generator usage after the call manifest is frozen."""
import argparse
import json
from collections import Counter
from pathlib import Path

from design import ARMS, OUT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grades", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--sensitivity", type=Path, help="Hidden grades after extracting a unique fenced function")
    p.add_argument("--function-sensitivity", type=Path, help="Hidden grades using a unique complete objective block")
    args = p.parse_args()
    freeze = json.loads((args.out / "submissions.json").read_text(encoding="utf-8"))
    manifest = freeze["records"]
    controlled = freeze["cohort"] == "controlled"
    grade_doc = json.loads(args.grades.read_text(encoding="utf-8"))
    grades = grade_doc if isinstance(grade_doc, list) else grade_doc["grades"]
    by_key = {(r["program_id"], r["arm"]): r for r in grades}
    if len(grades) != len(by_key) or set(by_key) != {(r["program_id"], r["arm"]) for r in manifest}:
        raise ValueError("Missing or duplicated decisions for the frozen candidate set")
    by_call = {(r["program_id"], r["arm"]): r for r in manifest}
    public = json.loads((args.out / "public_feedback.json").read_text(encoding="utf-8"))
    uids = [r["program_id"] for r in manifest if r["arm"] == "initial"]
    n_correct = sum(bool(by_key[uid,"initial"]["passed"]) for uid in uids)
    by_arm = {}
    for arm in ("initial", *ARMS):
        counts = Counter()
        for uid in uids:
            y0 = bool(by_key[uid, "initial"]["passed"])
            y = bool(by_key[uid, arm]["passed"])
            counts["passed"] += int(y)
            counts["fixed"] += int(not y0 and y)
            counts["regressed"] += int(y0 and not y)
            counts["retained"] += int(y0 and y)
            counts["still_failed"] += int(not y0 and not y)
        entries = [by_call[uid, arm] for uid in uids]
        by_arm[arm] = dict(counts, input_tokens=sum(r.get("input_tokens", 0) for r in entries),
                           output_tokens=sum(r.get("output_tokens", 0) for r in entries),
                           seconds=round(sum(r.get("seconds", 0) for r in entries), 3),
                           truncated=sum(not r.get("ended_with_eos", True) for r in entries))
    paired = {}
    for first, second in (("A", "B"), ("A", "C"), ("B", "C")):
        gain = [uid for uid in uids if by_key[uid,second]["passed"] and not by_key[uid,first]["passed"]]
        loss = [uid for uid in uids if by_key[uid,first]["passed"] and not by_key[uid,second]["passed"]]
        paired[f"{second}_vs_{first}"] = dict(gain=gain, loss=loss, ties=len(uids)-len(gain)-len(loss))
    compact = [dict(program_id=uid, public_initial=public[uid]["public_pass"],
                    **{arm:by_key[uid,arm]["status"] for arm in ("initial", *ARMS)})
               for uid in uids]
    summary = dict(initial_total=len(uids), initially_correct=n_correct,
                   initially_incorrect=len(uids)-n_correct, by_arm=by_arm, paired=paired, programs=compact)
    numeric = [uid for uid in uids if public[uid]["ordinary"].startswith("Ran successfully")
               and public[uid]["reference"].startswith(("PASS", "FAIL"))]
    summary["public_numeric_feedback_eligible"] = numeric
    sensitivity_text = []
    if args.sensitivity:
        records = json.loads(args.sensitivity.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            records = records["grades"]
        if len(records) != len(grades) or any(
                by_key[r["program_id"], r["arm"]]["response_sha256"] != r["response_sha256"] for r in records):
            raise ValueError("Sensitivity grades must refer to the same program responses")
        strict = dict(Counter(r["status"] for r in grades))
        relaxed = dict(Counter(r["status"] for r in records))
        limited = sum(r["status"] == "exception" and any("unsupported" in f.get("message", "").lower()
                      for f in r.get("details", {}).get("fixtures", [])) for r in records)
        success = {arm:sum(r["passed"] for r in records if r["arm"] == arm) for arm in ("initial", *ARMS)}
        summary["unique_fence_sensitivity"] = dict(strict_statuses=strict, extracted_statuses=relaxed,
                                                    interpreter_unsupported=limited, passes=success)
        sensitivity_text = ["", "## Retrospective extraction sensitivity", "",
            f"Scoring a unique fenced function despite surrounding prose changed the number of parser failures "
            f"from {strict.get('parse', 0)} to {relaxed.get('parse', 0)}. The hidden pass counts after extraction "
            f"were initial {success['initial']}, A {success['A']}, B {success['B']}, C {success['C']}. "
            f"The extracted-code grading recorded {relaxed.get('value', 0)} value mismatches and "
            f"{relaxed.get('exception', 0)} execution exceptions. At least one of the evaluator's unsupported "
            f"operations occurred in {limited} {'submission' if limited == 1 else 'submissions'}. These exceptions "
            "limit conclusions about unrestricted "
            "PyTorch execution. This sensitivity reused the same responses and did not change generation feedback."]
    if args.function_sensitivity:
        records = json.loads(args.function_sensitivity.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            records = records["grades"]
        if len(records) != len(grades) or any(
                by_key[r["program_id"], r["arm"]]["response_sha256"] != r["response_sha256"] for r in records):
            raise ValueError("Function-block grades must refer to the same program responses")
        success = {arm:[r["program_id"] for r in records if r["arm"] == arm and r["passed"]]
                   for arm in ("initial", *ARMS)}
        changed = [dict(program_id=r["program_id"], arm=r["arm"], pass_after_extraction=r["passed"]) for r in records
                   if r["passed"] != by_key[r["program_id"], r["arm"]]["passed"]]
        summary["unique_objective_block_sensitivity"] = dict(passing_programs=success, changes=changed)
        sensitivity_text += ["", "A second retrospective policy selected a unique complete objective-function "
            "block, allowing other fenced text in the reply. Hidden passes were " +
            ", ".join(f"{arm} {len(success[arm])}/{len(uids)}" for arm in ("initial", *ARMS)) +
            ". The extraction rule was applied uniformly across all archived replies without regeneration. " +
            f"[Complete decisions]({'../../' if controlled else '../'}challenge/{args.function_sensitivity.name})"]
        if "D3-2701" in success["C"]:
            sensitivity_text += ["", "The C response for D3 included a displayed formula and a separate Python "
                "function that restored the minus sign in the velocity target. That function passed the independent "
                "checks. Both strict scoring and extraction of a single fence rejected the reply's format. "
                "[Raw revision](calls/D3-2701-C.json)"]
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    population = "controlled synthetic" if controlled else "naturally generated"
    links = "../../" if controlled else "../"
    lines = [f"# One-attempt objective repair on {population} programs", "",
             f"The hidden evaluation initially passed {n_correct} of {len(uids)} {population} programs. "
             f"All {len(uids)} original programs received each repair prompt. "
             "Each final decision aggregates the independent fixtures for one program.", "",
             f"| Feedback | Passed / {len(uids)} | Fixed among initially failing | Broke among initially passing | "
             "Generated tokens | Generation seconds |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ("initial", *ARMS):
        row = by_arm[arm]
        fixed = "—" if arm == "initial" or len(uids) == n_correct else f"{row['fixed']}/{len(uids)-n_correct}"
        regressed = "—" if arm == "initial" or n_correct == 0 else f"{row['regressed']}/{n_correct}"
        lines.append(f"| {arm} | {row['passed']} | {fixed} | {regressed} | "
                     f"{row['output_tokens']} | {row['seconds']:.1f} |")
    lines += ["", "A receives ordinary execution feedback. B also receives reference discrepancies. "
              "C additionally receives per-example term diagnostics. The model, original code and repair seed "
              "match across the three conversations. Times are summed generation wall times on the local RTX 3080. "
              "Another GPU experiment ran during part of the study.", "",
              f"Numerical feedback was available for {len(numeric)}/{len(uids)} original programs. "
              "The other inputs received execution or output-interface messages. A dash marks an empty denominator "
              "or the initial condition.", "", "## Paired outcomes", "",
              "| Extra feedback versus simpler arm | Passed only with extra feedback | "
              "Passed only with simpler feedback | Ties |", "|---|---|---|---:|"]
    for name, values in paired.items():
        lines.append(f"| {name} | {', '.join(values['gain']) or '—'} | "
                     f"{', '.join(values['loss']) or '—'} | {values['ties']} |")
    lines += ["", "## Every original program", "",
              "| Program | Initial | A | B | C |", "|---|---|---|---|---|"]
    for r in compact:
        lines.append("| " + " | ".join([r["program_id"]] + [r[a] for a in ("initial", *ARMS)]) + " |")
    lines += sensitivity_text
    if controlled:
        lines += ["", "## Two inspected revisions", "",
            "In V2, averaging the reconstruction term over 40 pixels reduced its gradient to 0.025 times "
            "the expected magnitude. The posterior mean and log-variance gradients had scale 1 on all three "
            "public examples. C received those numbers. Its response discussed the KL formula and reproduced "
            "the original reconstruction mean and the original KL formula. The extracted function still failed "
            "the hidden value checks. [Initial program](calls/V2-2701-initial.json) · "
            "[C response with feedback](calls/V2-2701-C.json)", "",
            "D2 requires prediction of the clean image. Its starting function used the sampled noise as target "
            "and the correct sum-of-weights denominator. In the extracted revisions, A kept the original code. "
            "B changed squared error to absolute error. C changed the denominator to the batch size. "
            "All three kept the wrong target. [Initial program](calls/D2-2701-initial.json) · "
            "[A](calls/D2-2701-A.json) · [B](calls/D2-2701-B.json) · [C](calls/D2-2701-C.json)"]
    lines += ["", "[Frozen submissions](submissions.json) · [Public fixture feedback](public_feedback.json) · "
              f"[Independent hidden decisions]({links}challenge/{args.grades.name}) · "
              f"[Study design]({links}../../extensions/repair/README.md)", ""]
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(initially_correct=n_correct, by_arm=by_arm, paired=paired), indent=2))


if __name__ == "__main__":
    main()
