"""A1: per-check ablation and minimal suites, re-analysed from existing E1 results (no new probes).

    python phase2/followup/ablation.py --out phase2/results/followup/<run-id> \
        --e1 'phase2/results/e1/*/e1.jsonl' --sweep 'phase2/results/e1_sweep/sweep_01/sweep*.jsonl'

Uses every E1 probe and the L1 part of the sweep (random init, float64, default probe settings). A check
"catches" a bug if it fails on every probe of that bug, and "false-alarms" if it fails on any probe of a
correct variant. It then finds the smallest sets of checks that catch all eight bugs with no false alarm, with
and without the reference M.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import pathlib

from common import FAMILIES, cases, is_bug, pred, table, write

CHECKS = ("s_finite", "s_gradcheck", "m_reference", "c0", "encoder_rule", "c1")
LABEL = {"s_finite": "S-finite", "s_gradcheck": "S-grad", "m_reference": "M", "c0": "C0",
         "encoder_rule": "Enc.", "c1": "C1"}
# Sets are built from these; C1 is itself C0's rules with power checks plus the encoder rule.
SET_MEMBERS = ("s_finite", "s_gradcheck", "m_reference", "c0", "encoder_rule", "c1")
REFERENCE_FREE = ("s_finite", "s_gradcheck", "c0", "encoder_rule", "c1")


def read_rows(patterns: list[str], sweep_patterns: list[str]) -> list[dict]:
    rows = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            rows += [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]
    latest = {}
    for pat in sweep_patterns:
        for path in sorted(glob.glob(pat)):
            for line in pathlib.Path(path).read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("sub") != "L1":
                    continue
                key = "|".join(str(r.get(k)) for k in ("condition", "family", "implementation", "case", "seed"))
                if r.get("status") == "complete" or key not in latest:
                    latest[key] = r
    rows += list(latest.values())
    return [r for r in rows if r.get("status") == "complete"]


def status(row: dict, check: str) -> str:
    v = row.get(check)
    return v.get("status", "missing") if isinstance(v, dict) else "missing"


def tally(rows: list[dict]) -> dict:
    """counts[(family, case)][check] = {"n", "fail", "pass", "other"} over applicable probes."""
    out = {}
    for r in rows:
        key = (r["family"], r["case"])
        for c in CHECKS:
            s = status(r, c)
            if s in ("not_applicable", "skipped", "missing"):
                continue
            d = out.setdefault(key, {}).setdefault(c, {"n": 0, "fail": 0, "pass": 0, "other": 0})
            d["n"] += 1
            d["fail" if s == "fail" else "pass" if s == "pass" else "other"] += 1
    return out


def catches(counts, family, case, check) -> bool:
    d = counts.get((family, case), {}).get(check)
    return bool(d and d["n"] and d["fail"] == d["n"])


def false_alarms(counts, check) -> int:
    return sum(d.get(check, {}).get("fail", 0) for (f, c), d in counts.items() if not is_bug(f, c))


def minimal_sets(counts, members) -> tuple[int, list[tuple[str, ...]], int]:
    """Largest coverage reachable with checks that never false-alarm, and the smallest sets reaching it."""
    bugs = [(f, c) for f in FAMILIES for c in pred.CATALOG[f]["incorrect"]]
    clean = [m for m in members if false_alarms(counts, m) == 0]

    def cover(combo):
        return sum(any(catches(counts, f, c, m) for m in combo) for f, c in bugs)

    best = cover(clean)
    for k in range(1, len(clean) + 1):
        sets = [combo for combo in itertools.combinations(clean, k) if cover(combo) == best]
        if sets:
            return best, sets, len(bugs)
    return 0, [], len(bugs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--e1", nargs="*", default=["phase2/results/e1/*/e1.jsonl"])
    p.add_argument("--sweep", nargs="*", default=["phase2/results/e1_sweep/sweep_01/sweep*.jsonl"])
    args = p.parse_args(argv)
    rows = read_rows(args.e1, args.sweep)
    if not rows:
        raise SystemExit("no E1 rows found; check --e1 and --sweep")
    counts = tally(rows)

    per_bug = []
    for f in FAMILIES:
        for c in pred.CATALOG[f]["incorrect"]:
            n = max((d["n"] for d in counts.get((f, c), {}).values()), default=0)
            caught = [LABEL[k] for k in CHECKS if catches(counts, f, c, k)]
            partial = [f"{LABEL[k]} ({counts[(f, c)][k]['fail']}/{counts[(f, c)][k]['n']})" for k in CHECKS
                       if (f, c) in counts and k in counts[(f, c)] and 0 < counts[(f, c)][k]["fail"]
                       < counts[(f, c)][k]["n"]]
            per_bug.append({"family": f, "case": c, "probes": n, "caught_by": caught, "partial": partial})
    per_check = []
    for k in CHECKS:
        n_bugs = sum(catches(counts, f, c, k) for f in FAMILIES for c in pred.CATALOG[f]["incorrect"])
        correct_probes = sum(d.get(k, {}).get("n", 0) for (f, c), d in counts.items() if not is_bug(f, c))
        per_check.append({"check": k, "bugs_caught": n_bugs, "false_alarms": false_alarms(counts, k),
                          "correct_probes": correct_probes})
    cover_all, sets_all, n_bugs = minimal_sets(counts, SET_MEMBERS)
    cover_free, sets_free, _ = minimal_sets(counts, REFERENCE_FREE)
    missed_free = [f"{f} {c}" for f in FAMILIES for c in pred.CATALOG[f]["incorrect"]
                   if not any(catches(counts, f, c, m) for m in REFERENCE_FREE)]

    md = [
        "# A1: check ablation and minimal suites", "",
        f"{len(rows)} probes (E1 plus sweep L1). A check catches a bug if it fails on every probe of that bug.", "",
        "## Which checks catch each bug", "",
        table(["Bug", "Probes", "Caught by (every probe)", "Caught on some probes"],
              [[f"{b['family']} `{b['case']}`", b["probes"], ", ".join(b["caught_by"]) or "none",
                ", ".join(b["partial"]) or "-"] for b in per_bug]), "",
        "## Each check alone", "",
        table(["Check", "Bugs caught (of 8)", "False alarms / correct probes"],
              [[LABEL[c["check"]], c["bugs_caught"], f"{c['false_alarms']}/{c['correct_probes']}"]
               for c in per_check]), "",
        "## Smallest suites with no false alarms", "",
        f"- With M: {cover_all}/{n_bugs} bugs; smallest sets: "
        + "; ".join("{" + ", ".join(LABEL[m] for m in s) + "}" for s in sets_all) + ".",
        f"- Without M (gradient checks and relations only): {cover_free}/{n_bugs} bugs; smallest sets: "
        + "; ".join("{" + ", ".join(LABEL[m] for m in s) + "}" for s in sets_free)
        + f". Missed by every reference-free check: {', '.join(missed_free) or 'none'}.",
    ]
    write(args.out, "a1_ablation", {"probes": len(rows), "per_bug": per_bug, "per_check": per_check,
                                     "minimal_with_m": {"covered": cover_all, "sets": sets_all},
                                     "minimal_without_m": {"covered": cover_free, "sets": sets_free,
                                                           "missed": missed_free},
                                     "counts": {f"{f}/{c}": d for (f, c), d in counts.items()}},
          "\n".join(md))


if __name__ == "__main__":
    main()
