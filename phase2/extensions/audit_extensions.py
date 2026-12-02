"""Independently check the shipped extension records. Requires only Python 3.10+."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "phase2/results/extensions"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_offsets():
    local = RESULTS / "challenge"
    handoff = read(local / "sampling_estimates.json")
    archive = local / "anonymous_results.csv"
    require(digest(archive.read_bytes()) == handoff["anonymous_csv_sha256"], "unmatched local results digest")
    with archive.open(newline="", encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    labels = {r["id"]: r for r in read(local / "revealed.json")}
    keys = [(r["id"], int(r["seed"])) for r in rows]
    require(len(labels) == 10 and len(keys) == len(set(keys)) == 60 and
            set(keys) == {(i, s) for i in labels for s in range(45011, 45017)}, "local challenge design")
    def center(r):
        left, zero, right = [float(r[k]) for k in ("loss_minus","loss_zero","loss_plus")]
        curvature = (right-zero) + (left-zero)
        if curvature <= float(r["curvature_floor"]):
            require(r["status"] == "insufficient_curvature", "unidentified loss")
            return None
        est = float(r["h"]) / 2 * (left-right) / curvature
        require(r["status"] == "ok" and math.isclose(est, float(r["estimate"]), abs_tol=1e-12), "three-point estimate")
        return est
    estimates = {}
    for r in rows:
        val = center(r)
        if val is not None:
            estimates.setdefault(r["id"], []).append(val)
    for magnitude, value in handoff["sampling_estimates"].items():
        masked = next(i for i,r in labels.items() if r["family"].startswith("archived_") and
                      r["true_projection"] == float(magnitude))
        require(math.isclose(statistics.median(estimates[masked]), value, abs_tol=1e-12), "sampler handoff")
    external_dir = RESULTS / "diagnostic/lucidrains"
    expected = {"clean","target_bias","reduction_sum","detach_pred","target_x0","bias_negative","bias_positive"}
    require({p.stem for p in external_dir.glob("*.json")} == expected, "external cases")
    for version in sorted(expected):
        packet = read(external_dir / (version+".json"))
        records = packet["records"]
        require([r["seed"] for r in records] == list(range(93000,93010)), "external seeds")
        for r in records:
            require(r["version"] == version, "external source label")
            center(r["three_point"])
    return {"masked_queries":len(rows), "external_probes":70, "sampling_estimates":handoff["sampling_estimates"]}


def audit_sampling():
    path = RESULTS / "sampling"
    manifest = read(path / "manifest.json")
    sha = manifest.pop("signature")
    require(digest(json.dumps(manifest,sort_keys=True).encode()) == sha, "sampling signature")
    for spec, expected in manifest["files"].items():
        data = (ROOT/spec).read_bytes()
        require(digest(data) == expected, "sampling source or weights mismatch: "+spec)
    handoff_path = RESULTS / "challenge/sampling_estimates.json"
    est = read(handoff_path)["sampling_estimates"]
    seeds, doses = (17,29,43), ("0.01","0.03")
    require(manifest["seeds"] == list(seeds) and manifest["doses"] == list(doses) and
            (manifest["samples"],manifest["steps"],manifest["sampling_seed"]) == (10000,100,5050), "sampling plan")
    expected_keys = {(s, None, "clean") for s in seeds}
    arms = ("clean_plus","biased","known_minus","diagnosed_minus","post_brightness")
    expected_keys.update((s,b,a) for s in seeds for b in doses for a in arms)
    rows = {}
    for f in sorted((path/"rows").glob("*.json")):
        r = read(f)
        key = (r["seed"], r["dose"], r["arm"])
        require(key not in rows and key in expected_keys, "duplicate or unexpected sampling row")
        require(r["signature"] == sha and r["samples"] == 10000 and math.isfinite(r["feature_fd"]), "sampling metadata")
        require(digest((path/"images"/(f.stem+".png")).read_bytes()) == r["images_sha256"], "sample grid checksum")
        if r["arm"] == "diagnosed_minus":
            require(r["estimate_sha256"] == digest(handoff_path.read_bytes()) and
                    r["prediction_shift"] == -est[r["dose"]], "measured offset provenance")
        rows[key] = r
    require(set(rows) == expected_keys, "incomplete paired matrix")
    summary = {}
    for b in doses:
        summary[b] = []
        for s in seeds:
            clean = rows[s,None,"clean"]
            base = rows[s,b,"biased"]["feature_fd"] - clean["feature_fd"]
            brightness = rows[s,b,"post_brightness"]
            require(abs(brightness["pixel_mean"] - clean["pixel_mean"]) < 1e-6, "brightness control")
            recovery = None if base <= 0 else 1 - (rows[s,b,"diagnosed_minus"]["feature_fd"]-clean["feature_fd"])/base
            summary[b].append({"seed":s,"diagnosed_gap_recovery":recovery})
            t = read(path/"teacher"/f"s{s}_{b}.json")
            require(t["n"] == 1000 and [r["t"] for r in t["observations"]] == [50,500,950], "validation probe")
    replay = read(path/"replay.json")
    require(len(replay["replay"]) == 2 and all(r["identical"] for r in replay["replay"]), "sample replay digest")
    return {"score_rows":len(rows),"paired_recovery":summary}


def audit_repair(controlled=False, extraction=""):
    calls = RESULTS / ("repair/controlled/calls" if controlled else "repair/calls")
    suffix = ("_controlled" if controlled else "") + ("_"+extraction if extraction else "")
    grades = read(RESULTS / "challenge" / f"hidden_grades{suffix}.json")
    tasks = ("V1","V2","V3","D1","D2","D3")
    arms = ("initial","A","B","C")
    seeds = (2701,) if controlled else (701,1701)
    expected = {(f"{t}-{s}",a) for t in tasks for s in seeds for a in arms}
    index = {(r["program_id"],r["arm"]):r for r in grades}
    require(len(grades) == len(index) == len(expected) and set(index) == expected, "held-out grades incomplete")
    require({p.stem for p in calls.glob("*.json")} == {f"{uid}-{a}" for uid,a in expected}, "repair record count")
    counts = {a:Counter() for a in arms[1:]}
    for uid in sorted({k[0] for k in expected}):
        initial = read(calls/f"{uid}-initial.json")
        previous_feedback = None
        for a in arms:
            record = read(calls/f"{uid}-{a}.json")
            grade = index[uid,a]
            require(digest(record["response"].encode()) == grade["response_sha256"] == record["response_sha256"],
                    "held-out grade not associated with archived answer")
            if not (controlled and a == "initial"):
                reference = read(calls/f"{uid}-A.json") if controlled else initial
                s = int(uid.split("-")[1])
                require(record["settings"] == reference["settings"] and
                        record["sampling_seed"] == s + (a != "initial"), "unequal settings")
            else:
                require(record["origin"] == "controlled_fixture", "unclear controlled starting code provenance")
            fixtures = grade["details"]["fixtures"]
            require(grade["passed"] == (len(fixtures) == 4 and all(r["verdict"] == "pass" for r in fixtures)),
                    "program verdict")
            if a != "initial":
                require(record["messages"][-2]["content"] == initial["response"], "mismatched starting code")
                first_turns = read(calls/f"{uid}-A.json")["messages"][:-2] if controlled else initial["messages"]
                require(record["messages"][:-2] == first_turns, "mismatched original specification")
                feedback = record["messages"][-1]["content"]
                if previous_feedback is not None:
                    require(feedback.startswith(previous_feedback+"\n"), "feedback nesting")
                previous_feedback = feedback
                before, after = index[uid,"initial"]["passed"], grade["passed"]
                counts[a][{(True,True):"retained",(True,False):"regression",
                           (False,True):"repaired",(False,False):"persistent"}[before,after]] += 1
    return {"initial_pass":sum(r["passed"] for r in grades if r["arm"] == "initial"),"paired_programs":counts}


if __name__ == "__main__":
    print(json.dumps({"loss_estimation":audit_offsets(),"sampling":audit_sampling(),
                      "natural_repair":audit_repair(),"controlled_repair":audit_repair(controlled=True),
                      "natural_single_fence":audit_repair(extraction="single_fence"),
                      "controlled_single_fence":audit_repair(True,"single_fence"),
                      "natural_function_block":audit_repair(extraction="unique_function"),
                      "controlled_function_block":audit_repair(True,"unique_function")}, indent=2, allow_nan=False))
