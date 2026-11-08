"""Large E1 sweep: the 16-variant catalog under many probes, model states,
probe settings, and precisions. Extends run_e1.py; every probe goes through
the same ``run_e1.evaluate``.

Sub-experiments (seed counts are defaults; ``--scale`` multiplies them):

  L1 seeds      50 seeds, random images/noise/init, float64, with gradcheck.
                Detection and false-alarm rates with 95% Wilson intervals.
  L2 states     10 seeds on trained checkpoints (step 0/100/1000/5000, canonical
                loss) and, for the VAE, ``forced_prior`` (posterior = prior, so
                the encoder rule has no power by construction). With gradcheck.
  L3 probe      10 seeds per one-at-a-time change from the base probe: batch
                1/2/16/64; DDPM timesteps early/late/spread/random and delta
                scale 0.001/0.3; VAE beta pairs (0.3,0.7) (0,1) (1,10) (0.69,0.71).
                No gradcheck (S-grad does not depend on these settings' rules).
  L4 precision  20 seeds in float64, float32, and float32+TF32, no gradcheck.
                Rule records are rescored offline on a tolerance grid; M is
                scored on a grid inside each probe.

    python phase2/e1/sweep_e1.py --run-id sweep_01 --dry-run
    python phase2/e1/sweep_e1.py --run-id sweep_01                  # all, ~8k probes
    python phase2/e1/sweep_e1.py --run-id sweep_01 --only L1 --only L4
    python phase2/e1/sweep_e1.py --run-id sweep_01 --shard 0/2 --device cuda:0   # and 1/2 on cuda:1
    python phase2/e1/sweep_e1.py --run-id sweep_01 --summarize

Re-running the same command resumes: finished probes in the run directory
are skipped. Outputs go to phase2/results/e1_sweep/<run-id>/ (git-ignored).
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import pathlib
import sys
import time
import traceback
from dataclasses import replace
from typing import Any, Iterator

import torch

import run_e1
from run_e1 import DEFAULT_CONFIG, ProbeConfig
import checkpoints as ckpt
import predictions as pred
import rules

OUT_ROOT = run_e1.REPO / "phase2" / "results" / "e1_sweep"
SUBS = ("L1", "L2", "L3", "L4")
DEFAULT_SEEDS = {"L1": 50, "L2": 10, "L3": 10, "L4": 20}
SEED_BASE = {"L1": 10_000, "L2": 20_000, "L3": 30_000, "L4": 40_000}

BASE = replace(DEFAULT_CONFIG, images="random")
FLOAT32_TOL = {"rule_atol": 1e-5, "rule_rtol": 1e-3, "input_tol": 1e-5, "m_atol": 1e-5, "m_rtol": 1e-3}
RULE_TOLERANCE_GRID = ((1e-9, 1e-7), (1e-7, 1e-5), (1e-6, 1e-4), (1e-5, 1e-3), (1e-4, 1e-2), (1e-3, 1e-1))
INPUT_TOLERANCE_GRID = (1e-8, 1e-6, 1e-5, 1e-4)


def conditions(sub: str, family: str) -> list[tuple[str, ProbeConfig]]:
    """(condition name, probe config) pairs of one sub-experiment for one family."""
    if sub == "L1":
        return [("base", BASE)]
    if sub == "L2":
        states = [ckpt.state_name(s) for s in ckpt.TRAIN_STEPS]
        if family == "vae":
            states.append("forced_prior")
        return [(s, replace(BASE, state=s)) for s in states]
    if sub == "L3":
        out = [(f"batch_{b}", replace(BASE, batch=b, gradcheck=False)) for b in (1, 2, 16, 64)]
        if family == "ddpm":
            out += [
                ("t_early", replace(BASE, timesteps=(0, 1, 2, 3), gradcheck=False)),
                ("t_late", replace(BASE, timesteps=(996, 997, 998, 999), gradcheck=False)),
                ("t_spread", replace(BASE, timesteps=(0, 333, 666, 999), gradcheck=False)),
                ("t_random", replace(BASE, timesteps="random", gradcheck=False)),
                ("delta_0.001", replace(BASE, delta_scale=0.001, gradcheck=False)),
                ("delta_0.3", replace(BASE, delta_scale=0.3, gradcheck=False)),
            ]
        else:
            out += [(f"betas_{b1:g}_{b2:g}", replace(BASE, betas=(b1, b2), gradcheck=False))
                    for b1, b2 in ((0.3, 0.7), (0.0, 1.0), (1.0, 10.0), (0.69, 0.71))]
        return out
    if sub == "L4":
        return [("float64", replace(BASE, gradcheck=False)),
                ("float32", replace(BASE, dtype="float32", gradcheck=False, **FLOAT32_TOL)),
                ("float32_tf32", replace(BASE, dtype="float32", tf32=True, gradcheck=False, **FLOAT32_TOL))]
    raise ValueError(sub)


def jobs(subs, scale: float, families, impls) -> Iterator[dict]:
    for sub in subs:
        n = max(1, round(DEFAULT_SEEDS[sub] * scale))
        seeds = range(SEED_BASE[sub], SEED_BASE[sub] + n)
        for family in families:
            for cond, cfg in conditions(sub, family):
                for impl in impls:
                    for label in ("correct", "incorrect"):
                        for case in pred.CATALOG[family][label]:
                            for seed in seeds:
                                yield {"sub": sub, "condition": cond, "family": family, "impl": impl,
                                       "case": case, "label": label, "seed": seed, "cfg": cfg}


def job_key(j: dict) -> str:
    return "|".join(str(j[k]) for k in ("sub", "condition", "family", "impl", "case", "seed")).lower()


def row_key(r: dict) -> str:
    return "|".join(str(r[k]) for k in ("sub", "condition", "family", "implementation", "case", "seed")).lower()


def read_rows(outdir: pathlib.Path) -> list[dict]:
    rows = []
    for path in sorted(outdir.glob("sweep*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut by an interrupted write; the probe is re-run
    # Keep the latest complete record per probe.
    latest: dict[str, dict] = {}
    for r in rows:
        k = row_key(r)
        if r.get("status") == "complete" or k not in latest:
            latest[k] = r
    return list(latest.values())


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


ABBR = {"pass": "P", "fail": "F", "insufficient_evidence": "IE", "pass_with_gaps": "GAP",
        "not_applicable": "n/a", "inconclusive": "INC", "execution_failure": "ERR",
        "skipped": "skip", "missing": "?"}


def cell(counter: collections.Counter) -> str:
    n = sum(counter.values())
    if len(counter) == 1:
        s = next(iter(counter))
        return f"{ABBR.get(s, s)} {n}/{n}" if s not in ("not_applicable", "skipped") else ABBR.get(s, s)
    return " ".join(f"{ABBR.get(s, s)}{c}" for s, c in counter.most_common())


def rescored(row: dict, atol: float, rtol: float, input_tol: float | None) -> dict[str, str]:
    """C0 / Enc. / C1 statuses of one probe at another rule tolerance."""
    if row["family"] == "vae":
        d_raw, d_pow = rules.rescore(row["decoder_rule"], atol, rtol)
        _, e_pow = rules.rescore(row["encoder_rule"], atol, rtol)
        return {"c0": d_raw, "encoder_rule": e_pow, "c1": rules.aggregate([d_pow, e_pow])}
    raw, powd = rules.rescore(row["ddpm_rule"], atol, rtol, input_tol)
    return {"c0": raw, "encoder_rule": rules.NOT_APPLICABLE, "c1": rules.aggregate([powd])}


def summarize(rows: list[dict]) -> dict[str, Any]:
    done = [r for r in rows if r.get("status") == "complete"]
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in done:
        groups[(r["sub"], r["condition"], r["family"], r["case"])].append(r)

    cells = []
    for (sub, cond, family, case), rr in sorted(groups.items()):
        label = rr[0]["label"]
        entry = {"sub": sub, "condition": cond, "family": family, "case": case, "label": label,
                 "probes": len(rr), "methods": {}}
        for m in pred.METHODS:
            statuses = [run_e1.status_of(r, m) for r in rr]
            counts = collections.Counter(statuses)
            scored = [s for s in statuses if s != "skipped"]
            k = sum(s == "fail" for s in scored)
            expected = pred.PREDICTED[(family, case)][m]
            entry["methods"][m] = {
                "counts": dict(counts), "fail": k, "scored": len(scored),
                "fail_rate": k / len(scored) if scored else None,
                "fail_rate_ci95": wilson(k, len(scored)) if scored else None,
                "table1_prediction": expected,
                "matches_table1": sum(s == expected for s in scored),
            }
        cells.append(entry)

    # Precision study: rescoring on the tolerance grid.
    grid = []
    for cond in sorted({r["condition"] for r in done if r["sub"] == "L4"}):
        rr = [r for r in done if r["sub"] == "L4" and r["condition"] == cond]
        input_tol = rules.DDPM_INPUT_TOL if cond == "float64" else FLOAT32_TOL["input_tol"]
        for atol, rtol in RULE_TOLERANCE_GRID:
            for m in ("c0", "encoder_rule", "c1"):
                grid.append(_grid_entry(cond, "rule", m, atol, rtol, input_tol, rr,
                                        lambda r, m=m: rescored(r, atol, rtol, input_tol)[m]))
        for atol, rtol in run_e1.M_TOLERANCE_GRID:
            grid.append(_grid_entry(cond, "m", "m_reference", atol, rtol, None, rr,
                                    lambda r: r["m_reference"].get("tolerance_grid", {}).get(f"{atol:g},{rtol:g}", "missing")))
    inconclusive = []
    for cond in sorted({r["condition"] for r in done if r["sub"] == "L4"}):
        rr = [r for r in done if r["sub"] == "L4" and r["condition"] == cond and r["family"] == "ddpm"]
        res = [r["ddpm_rule"].get("input_max_residual") for r in rr if "input_max_residual" in r["ddpm_rule"]]
        inconclusive.append({"condition": cond, "probes": len(res),
                             "max_input_residual": max(res) if res else None,
                             "inconclusive_at": {f"{t:g}": sum(x > t for x in res) for t in INPUT_TOLERANCE_GRID}})

    return {
        "probes_total": len(rows), "probes_complete": len(done),
        "probes_with_errors": [row_key(r) for r in rows if r.get("status") != "complete"],
        "note": ("Seeds, implementations, states and settings are repeated probes of 16 planted "
                 "variants on two local implementations that share loss code."),
        "cells": cells, "tolerance_grid": grid, "ddpm_input_residuals": inconclusive,
    }


def _grid_entry(cond, kind, method, atol, rtol, input_tol, rr, status_fn) -> dict:
    correct = [status_fn(r) for r in rr if r["label"] == "correct"]
    per_case = {}
    for family in run_e1.FAMILIES:
        for case in pred.CATALOG[family]["incorrect"]:
            st = [status_fn(r) for r in rr if r["family"] == family and r["case"] == case]
            if st:
                per_case[f"{family}/{case}"] = sum(s == "fail" for s in st) / len(st)
    return {"condition": cond, "kind": kind, "method": method, "atol": atol, "rtol": rtol,
            "input_tol": input_tol,
            "correct_probes": len(correct),
            "false_alarm_rate": sum(s == "fail" for s in correct) / len(correct) if correct else None,
            "correct_no_verdict_rate": (sum(s not in ("pass", "fail", "not_applicable") for s in correct) / len(correct)
                                        if correct else None),
            "incorrect_detection_rate": per_case}


def report_markdown(summary: dict) -> str:
    out = ["# E1 sweep report", "",
           f"{summary['probes_complete']} complete probes of {summary['probes_total']} recorded; "
           f"{len(summary['probes_with_errors'])} with runner errors.", "",
           "Cells give status counts over probes (F = fail = detected, P = pass, IE = insufficient evidence, "
           "GAP = pass with gaps, INC = inconclusive, ERR = execution failure). "
           "`≠T1` marks cells where some probes differ from the Table 1 prediction.", ""]
    by_sub = collections.defaultdict(list)
    for c in summary["cells"]:
        by_sub[c["sub"]].append(c)
    titles = {"L1": "L1: many seeds (random init, float64)", "L2": "L2: trained and designed model states",
              "L3": "L3: probe settings", "L4": "L4: precision (statuses at the run-time tolerances)"}
    for sub in SUBS:
        if sub not in by_sub:
            continue
        out += [f"## {titles[sub]}", ""]
        conds = list(dict.fromkeys(c["condition"] for c in by_sub[sub]))
        for cond in conds:
            if len(conds) > 1:
                out += [f"### {cond}", ""]
            head = ["Variant", "n"] + [pred.METHOD_LABELS[m] for m in pred.METHODS]
            out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            for c in [c for c in by_sub[sub] if c["condition"] == cond]:
                row = [f"{c['family'].upper()} `{c['case']}`" + (" (correct)" if c["label"] == "correct" else ""),
                       str(c["probes"])]
                for m in pred.METHODS:
                    info = c["methods"][m]
                    text = cell(collections.Counter(info["counts"]))
                    if sub == "L1" and info["scored"]:
                        lo, hi = info["fail_rate_ci95"]
                        text += f" [{lo:.2f},{hi:.2f}]"
                    if info["scored"] and info["matches_table1"] < info["scored"]:
                        text += " ≠T1"
                    row.append(text)
                out.append("| " + " | ".join(row) + " |")
            out.append("")
        if sub == "L1":
            out += ["Brackets: 95% Wilson interval of the fail (detection) rate.", ""]

    if summary["tolerance_grid"]:
        out += ["## L4: tolerance grid", "",
                "False-alarm rate over correct-variant probes and detection rate per incorrect variant, "
                "for each (atol, rtol). The report's tolerances are 1e-7/1e-5 in float64 and 1e-5/1e-3 in float32.", ""]
        cases = list(summary["tolerance_grid"][0]["incorrect_detection_rate"])
        head = ["Precision", "Method", "atol", "rtol", "False alarms", "No verdict (correct)"] + cases
        out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for g in summary["tolerance_grid"]:
            fa = "" if g["false_alarm_rate"] is None else f"{g['false_alarm_rate']:.3f}"
            nv = "" if g["correct_no_verdict_rate"] is None else f"{g['correct_no_verdict_rate']:.3f}"
            det = [f"{g['incorrect_detection_rate'].get(c, float('nan')):.2f}" for c in cases]
            out.append("| " + " | ".join([g["condition"], pred.METHOD_LABELS[g["method"]],
                                          f"{g['atol']:g}", f"{g['rtol']:g}", fa, nv] + det) + " |")
        out.append("")
        out += ["DDPM network-input residual (inconclusive probes per input tolerance):", "",
                "| Precision | Probes | Max residual | " + " | ".join(f"tol {t:g}" for t in INPUT_TOLERANCE_GRID) + " |",
                "|" + "---|" * (3 + len(INPUT_TOLERANCE_GRID))]
        for d in summary["ddpm_input_residuals"]:
            mx = "" if d["max_input_residual"] is None else f"{d['max_input_residual']:.2e}"
            out.append(f"| {d['condition']} | {d['probes']} | {mx} | "
                       + " | ".join(str(d["inconclusive_at"][f"{t:g}"]) for t in INPUT_TOLERANCE_GRID) + " |")
        out.append("")
    return "\n".join(out) + "\n"


def write_summary(outdir: pathlib.Path) -> dict:
    summary = summarize(read_rows(outdir))
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (outdir / "sweep_report.md").write_text(report_markdown(summary), encoding="utf-8")
    return summary


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True, help="same id = resume")
    p.add_argument("--only", choices=SUBS, action="append", help="sub-experiments to run (repeatable)")
    p.add_argument("--family", choices=run_e1.FAMILIES, action="append")
    p.add_argument("--implementation", choices=["a", "b"], action="append")
    p.add_argument("--scale", type=float, default=1.0, help="multiply every seed count (e.g. 0.2 for a quick pass)")
    p.add_argument("--shard", default="0/1", help="k/n: run every n-th probe starting at k")
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-root", type=pathlib.Path, default=run_e1.PILOT / "data")
    p.add_argument("--out-root", type=pathlib.Path, default=OUT_ROOT)
    p.add_argument("--checkpoint-dir", type=pathlib.Path, help="default: <out-root>/checkpoints")
    p.add_argument("--dry-run", action="store_true", help="print probe counts and exit")
    p.add_argument("--train-only", action="store_true",
                   help="train the L2 checkpoints and exit (do this once before running shards in parallel)")
    p.add_argument("--summarize", action="store_true", help="only rebuild summary.json and sweep_report.md")
    args = p.parse_args()

    outdir = args.out_root / args.run_id
    if args.summarize:
        write_summary(outdir)
        print((outdir / "sweep_report.md").read_text(encoding="utf-8"))
        return

    subs = args.only or list(SUBS)
    families = args.family or list(run_e1.FAMILIES)
    impls = args.implementation or list(run_e1.IMPLEMENTATIONS)
    k, n = (int(v) for v in args.shard.split("/"))
    all_jobs = list(jobs(subs, args.scale, families, impls))
    mine = all_jobs[k::n]

    counts = collections.Counter((j["sub"], j["cfg"].gradcheck) for j in mine)
    print(f"{len(mine)} probes in shard {k}/{n} (of {len(all_jobs)}):")
    for (sub, gcheck), c in sorted(counts.items()):
        print(f"  {sub}: {c} probes{' with gradcheck' if gcheck else ''}")
    if args.dry_run and not args.train_only:
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit("CUDA is not available; pass --device cpu for a smoke test.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or (args.out_root / "checkpoints")
    manifest = run_e1.manifest(args, device)
    manifest.update({"experiment": "E1 sweep", "shard": args.shard, "subs": subs, "scale": args.scale,
                     "probes_in_shard": len(mine), "checkpoint_dir": str(ckpt_dir),
                     "train": {"seed": ckpt.TRAIN_SEED, "steps": ckpt.TRAIN_STEPS,
                               "batch": ckpt.TRAIN_BATCH, "lr": ckpt.TRAIN_LR}})
    for name in ("sweep_e1.py", "checkpoints.py"):
        manifest["source_sha256"][f"phase2/e1/{name}"] = hashlib.sha256((run_e1.HERE / name).read_bytes()).hexdigest()
    mdir = outdir / "manifests"
    mdir.mkdir(exist_ok=True)
    (mdir / f"{time.strftime('%Y%m%d_%H%M%S')}_shard{k}of{n}.json").write_text(json.dumps(manifest, indent=2))

    finished = {row_key(r) for r in read_rows(outdir) if r.get("status") == "complete"}
    todo = [j for j in mine if job_key(j) not in finished]
    print(f"{len(mine) - len(todo)} already finished, {len(todo)} to run", flush=True)

    datasets = {f: run_e1.load_dataset(f, args.data_root) for f in families}

    # Trained checkpoints for L2, shared by all shards and runs.
    if args.train_only or any(j["sub"] == "L2" for j in todo):
        for family in families:
            for impl in impls:
                if not all(ckpt.checkpoint_path(ckpt_dir, family, impl, ckpt.state_name(s)).exists()
                           for s in ckpt.TRAIN_STEPS):
                    print(f"training {family} {impl.upper()} checkpoints -> {ckpt_dir}", flush=True)
                    ckpt.train(family, impl, datasets[family], device, ckpt_dir)
    if args.train_only:
        print("checkpoints ready in", ckpt_dir)
        return
    states: dict[tuple, dict] = {}

    log_path = outdir / f"sweep.shard{k}of{n}.jsonl"
    start = time.perf_counter()
    with log_path.open("a", encoding="utf-8") as log:
        for i, j in enumerate(todo, 1):
            cfg: ProbeConfig = j["cfg"]
            try:
                state = None
                if cfg.state != "init":
                    key = (j["family"], j["impl"], cfg.state)
                    if key not in states:
                        states[key] = ckpt.load_state(ckpt_dir, *key)
                    state = states[key]
                row = run_e1.evaluate(j["family"], j["impl"], j["case"], j["label"], j["seed"],
                                      datasets[j["family"]], device, cfg, state)
            except Exception as exc:
                row = {"family": j["family"], "implementation": j["impl"].upper(), "case": j["case"],
                       "label": j["label"], "seed": j["seed"], "status": "error",
                       "error": repr(exc), "traceback": traceback.format_exc()}
            row.update({"sub": j["sub"], "condition": j["condition"], "config": cfg.to_json()})
            log.write(json.dumps(row) + "\n")
            log.flush()
            if i % 25 == 0 or i == len(todo) or row["status"] != "complete":
                elapsed = time.perf_counter() - start
                eta = elapsed / i * (len(todo) - i)
                brief = " ".join(f"{pred.METHOD_LABELS[m]}={run_e1.status_of(row, m)}" for m in pred.METHODS)
                print(f"[{i}/{len(todo)} {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min] {j['sub']} "
                      f"{j['condition']} {j['family']} {j['impl'].upper()} {j['case']} seed={j['seed']} "
                      f"{row['status']} {brief}", flush=True)
            if i % 200 == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    summary = write_summary(outdir)
    print(f"summary: {summary['probes_complete']} complete probes; report at {outdir / 'sweep_report.md'}")
    print("SWEEP_FINISHED", outdir, flush=True)


if __name__ == "__main__":
    main()
