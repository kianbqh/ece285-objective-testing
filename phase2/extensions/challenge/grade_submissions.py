"""Score the frozen 48 model replies and reconcile paired inputs and token budgets."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "phase2/extensions/repair"))
from hidden_repair import GEOMETRIES, TASKS, check
from safe_program import compile_program

RESULTS = ROOT / "phase2/results/extensions"


def check_oracle():
    # The public feedback code implements the same specification independently.
    from public_check import reference as public_reference
    for task in TASKS:
        def control(*args):
            return public_reference(task, *args)
        assert check(control, task)["pass"], task
        assert not check(lambda *args: control(*args).detach(), task)["pass"], task
        assert not check(lambda *args: control(*args) + 0.02, task)["pass"], task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--cohort", choices=("natural","controlled"), default="natural")
    parser.add_argument("--single-fence", action="store_true",
                        help="Post-hoc format sensitivity; score the unedited body of one fenced block.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_oracle()
    print(f"Verified six positive and twelve negative controls on {len(GEOMETRIES)} fixtures each.")
    if args.self_check:
        return
    controlled = args.cohort == "controlled"
    call_dir = RESULTS / ("repair/controlled/calls" if controlled else "repair/calls")
    seeds = (2701,) if controlled else (701,1701)
    paths = list(call_dir.glob("*.json"))
    arms = ("initial", "A", "B", "C")
    expected = {f"{task}-{seed}-{arm}" for task in TASKS for seed in seeds for arm in arms}
    if {p.stem for p in paths} != expected:
        raise ValueError("The complete cohort archive is required for held-out grading.")
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in paths}
    grades = []
    for task in TASKS:
        for seed in seeds:
            uid = f"{task}-{seed}"
            initial = records[f"{uid}-initial"]
            for arm in arms:
                row = records[f"{uid}-{arm}"]
                assert (row["arm"], row["program_id"], row["task"]) == (arm, uid, task)
                if not (controlled and arm == "initial"):
                    paired_settings = records[f"{uid}-A"] if controlled else initial
                    assert row["settings"] == paired_settings["settings"] and row["model_revision"] == paired_settings["model_revision"]
                    assert row["sampling_seed"] == seed + (arm != "initial")
                    assert row["output_tokens"] <= row["settings"]["max_new_tokens"]
                answer = row["response"]
                assert hashlib.sha256(answer.encode()).hexdigest() == row["response_sha256"]
                if arm != "initial":
                    if not controlled:
                        assert row["messages"][:-2] == initial["messages"]
                    assert row["messages"][-2] == {"role":"assistant", "content":initial["response"]}
                extracted = False
                if args.single_fence and answer.count("```") == 2:
                    block = re.search(r"(?im)^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)^\s*```[ \t]*(?:\r?$)", answer, re.DOTALL)
                    if block:
                        answer = block.group(1)
                        extracted = True
                try:
                    candidate = compile_program(answer)
                except (SyntaxError, TypeError, RuntimeError, ValueError) as exc:
                    result = {"pass":False,"fixtures":[],"parse_error":str(exc)[:200]}
                else:
                    result = check(candidate, task)
                failures = [r["verdict"] for r in result["fixtures"] if r["verdict"] != "pass"]
                status = "parse" if "parse_error" in result else (failures[0] if failures else "pass")
                grades.append(dict(program_id=uid, arm=arm, passed=result["pass"], status=status, extracted=extracted,
                                   response_sha256=row["response_sha256"], details=result))
    suffix = ("_controlled" if controlled else "") + ("_single_fence" if args.single_fence else "")
    destination = args.out or RESULTS / "challenge" / f"hidden_grades{suffix}.json"
    destination.write_text(json.dumps(grades, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for arm in arms:
        print(arm, sum(x["passed"] for x in grades if x["arm"] == arm), "/",len(TASKS)*len(seeds),"programs")


if __name__ == "__main__":
    main()
