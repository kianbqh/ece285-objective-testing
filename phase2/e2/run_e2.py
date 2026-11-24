"""E2 runner: the E1 checks on an external library, through an adapter.

    # one version of one target (imports the library from that copy)
    python phase2/e2/run_e2.py probe --target pythae --version clean --adapter adapters.pythae:Adapter \
        --targets-dir phase2/e2/targets --out phase2/results/e2/<run-id>

    # every version of a target, each in its own process, then the summary
    python phase2/e2/run_e2.py all --target pythae --adapter adapters.pythae:Adapter --out phase2/results/e2/<run-id>
    python phase2/e2/run_e2.py summarize --out phase2/results/e2/<run-id>

Probes are built like E1's (random image selection, seeded init, fixed noise and timesteps, float64), so the
verdicts can be compared cell by cell with E1. `--settings` takes JSON objects of library options; the clean
version is run under each, and any alarm there is a false alarm on unmodified code.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import pathlib
import subprocess
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "followup"))

import torch  # noqa: E402

from common import FAMILIES, load_dataset, pred, ref, rules, run_e1, table  # noqa: E402

TARGET_FAMILY = {"pythae": "vae", "lucidrains": "ddpm"}
VERSIONS = {"vae": ["clean"] + pred.CATALOG["vae"]["incorrect"], "ddpm": ["clean"] + pred.CATALOG["ddpm"]["incorrect"]}
SEED_BASE = 90000
CHECKS = ("s_finite", "m_reference", "c0", "encoder_rule", "c1")
LABEL = {"s_finite": "S-finite", "m_reference": "M", "c0": "C0", "encoder_rule": "Enc.", "c1": "C1"}
TOL = {"atol": rules.ATOL, "rtol": rules.RTOL}
SOURCE_MODULE = {"pythae": "pythae.models.beta_vae.beta_vae_model",
                 "lucidrains": "denoising_diffusion_pytorch.denoising_diffusion_pytorch"}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def load_adapter(spec: str):
    module, cls = spec.split(":")
    return getattr(importlib.import_module(module), cls)()


def timed(fn):
    start = time.perf_counter()
    try:
        out = fn()
    except Exception as exc:
        out = {"status": "execution_failure", "error": repr(exc), "traceback": traceback.format_exc()}
    return out, time.perf_counter() - start


def probe(adapter, family, seed, ds, settings, dtype=torch.float64, device=torch.device("cpu")) -> dict:
    cfg = run_e1.ProbeConfig(images="random", gradcheck=False)
    x = run_e1.probe_images(ds, family, seed, cfg).to(device=device, dtype=dtype)
    t = run_e1.probe_timesteps(cfg, seed, device)
    torch.manual_seed(seed)
    row = {"family": family, "seed": seed, "settings": settings}
    if family == "vae":
        noise = torch.randn(x.shape[0], settings.get("latent_dim", 16), device=device, dtype=dtype)
        setup, _ = timed(lambda: adapter.setup(seed, x, noise, settings) or {"status": "ok"})
        if setup.get("status") == "execution_failure":
            return {**row, "status": "setup_failure", "error": setup}
        params = adapter.parameters()
        def health():
            loss = adapter.candidate()["loss"]
            row["loss_requires_grad"] = loss.requires_grad
            return run_e1.s_finite(loss, params)
        row["s_finite"], _ = timed(health)

        def m():
            cur = adapter.candidate()
            return ref.compare_loss_and_gradients(cur["loss"], adapter.reference_loss(cur["outputs"]), params, **TOL)
        row["m_reference"], _ = timed(m)
        dec, _ = timed(lambda: rules.vae_decoder_rule(lambda b: adapter.forward_at_beta(b)["loss"],
                                                      adapter.decoder_parameters(), **TOL))
        enc, _ = timed(lambda: rules.vae_encoder_rule(adapter.forward_at_beta, adapter.encoder_parameters(), **TOL))
        row["decoder_rule"], row["encoder_rule"] = dec, enc
        row["c0"] = {"status": dec.get("raw_status", dec["status"])}
        row["c1"] = {"status": rules.aggregate([dec["status"], enc["status"]])}
    else:
        noise = torch.randn_like(x)
        setup, _ = timed(lambda: adapter.setup(seed, x, noise, t, settings) or {"status": "ok"})
        if setup.get("status") == "execution_failure":
            return {**row, "status": "setup_failure", "error": setup}
        params = adapter.parameters()
        weights = adapter.declared_weights(t)
        def health():
            loss = adapter.candidate_call(x, noise, t)["loss"]
            row["loss_requires_grad"] = loss.requires_grad
            return run_e1.s_finite(loss, params)
        row["s_finite"], _ = timed(health)

        def m():
            cur = adapter.candidate_call(x, noise, t)
            return ref.compare_loss_and_gradients(cur["loss"], adapter.reference_loss(cur["prediction"], noise, t),
                                                  params, **TOL)
        row["m_reference"], _ = timed(m)
        dd, _ = timed(lambda: rules.ddpm_fixed_xt_rule(adapter.candidate_call, x, noise, t, params, weights,
                                                       delta_seed=seed + 2000, **TOL))
        row["ddpm_rule"] = dd
        row["encoder_rule"] = {"status": rules.NOT_APPLICABLE}
        row["c0"] = {"status": dd.get("raw_status", dd["status"])}
        row["c1"] = {"status": rules.aggregate([dd["status"]])}
        _, secondary = rules.rescore(dd, **TOL, input_tol=1e-5)
        row["secondary_ddpm"] = {"input_tol": 1e-5, "rule_status": secondary,
                                 "c1": rules.aggregate([secondary])}
    for k in ("m_reference",):
        if isinstance(row.get(k), dict):
            row[k].pop("gradient_details", None)
    row["status"] = "complete"
    return row


def cmd_probe(args):
    family = TARGET_FAMILY[args.target]
    copy = (args.targets_dir / args.target / args.version).resolve()
    if not copy.exists():
        raise SystemExit(f"{copy} does not exist; run prepare_targets.py first")
    sys.path.insert(0, str(copy / "src") if (copy / "src").exists() else str(copy))
    sys.path.insert(0, str(HERE))
    source = pathlib.Path(importlib.import_module(SOURCE_MODULE[args.target]).__file__).resolve()
    target = json.loads((args.targets_dir / "targets.json").read_text(encoding="utf-8"))[args.target]
    digest = hashlib.sha256(source.read_text(encoding="utf-8").encode()).hexdigest()
    if source != (copy / target["file"]).resolve() or digest != target["versions"][args.version]["file_sha256"]:
        raise RuntimeError(f"Wrong import path or source digest for {args.target}/{args.version}: {source}")
    adapter = load_adapter(args.adapter)
    ds = load_dataset(family, args.data_root)
    settings_list = [json.loads(s) for s in args.settings] if args.version == "clean" else [json.loads(args.settings[0])]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.target}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        for settings in settings_list:
            for k in range(args.seeds):
                try:
                    row = probe(adapter, family, SEED_BASE + k, ds, settings, device=torch.device(args.device))
                except Exception as exc:
                    row = {"status": "probe_failure", "family": family, "seed": SEED_BASE + k,
                           "settings": settings, "error": repr(exc), "traceback": traceback.format_exc()}
                row.update({"target": args.target, "version": args.version,
                            "library_file": target["file"], "target_commit": target["commit"],
                            "source_sha256": digest, "device": args.device})
                f.write(json.dumps(row, default=str) + "\n")
                f.flush()
                print(f"{args.target} {args.version} seed {SEED_BASE + k} {json.dumps(settings)}: "
                      + " ".join(f"{LABEL[c]}={row.get(c, {}).get('status', row.get('status'))}" for c in CHECKS),
                      flush=True)


def cmd_all(args):
    args.out.mkdir(parents=True, exist_ok=True)
    plan_file = args.out / f"{args.target}_plan.json"
    if plan_file.exists() or (args.out / f"{args.target}.jsonl").exists():
        raise SystemExit(f"Existing {args.target} results in {args.out}; choose a new run directory")
    versions = VERSIONS[TARGET_FAMILY[args.target]]
    settings = [json.loads(s) for s in args.settings]
    if args.seeds < 1 or len({json.dumps(s, sort_keys=True) for s in settings}) != len(settings):
        raise ValueError("Use positive seeds and distinct settings")
    expected = [{"version": version, "seed": SEED_BASE+k, "settings": s}
                for version in versions for s in (settings if version == "clean" else settings[:1])
                for k in range(args.seeds)]
    packages = {p: importlib.metadata.version(p) for p in ["torch", "torchvision", "numpy"]}
    plan = {"target": args.target, "adapter": args.adapter, "device": args.device, "dtype": "float64",
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
            "python": sys.version, "packages": packages,
            "device_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else "CPU",
            "started_utc": datetime.now(timezone.utc).isoformat(), "expected": expected, "workers": {}}
    write_json(plan_file, plan)
    for version in versions:
        cmd = [sys.executable, __file__, "probe", "--target", args.target, "--version", version, "--adapter",
               args.adapter, "--targets-dir", str(args.targets_dir), "--out", str(args.out), "--seeds",
               str(args.seeds), "--device", args.device, "--settings", *args.settings]
        if args.data_root:
            cmd += ["--data-root", str(args.data_root)]
        started = time.perf_counter()
        worker = subprocess.run(cmd, check=False)
        plan["workers"][version] = {"exit_code": worker.returncode, "elapsed_seconds": time.perf_counter()-started}
        write_json(plan_file, plan)
    plan["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(plan_file, plan)
    if any(w["exit_code"] for w in plan["workers"].values()):
        raise SystemExit("Worker failed; run summarize to see missing probes")


def cmd_summarize(args):
    rows = []
    for path in sorted(args.out.glob("*.jsonl")):
        rows += [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    md = ["# E2: the E1 checks on external libraries", ""]
    summary = {}
    plans = {v["target"]: v for f in args.out.glob("*_plan.json")
             for v in [json.loads(f.read_text(encoding="utf-8"))]}
    integrity = {}
    def identity(r):
        return (r["version"], r["seed"], json.dumps(r["settings"], sort_keys=True))
    for target in sorted(set(plans) | {r["target"] for r in rows}):
        family = TARGET_FAMILY[target]
        tr = [r for r in rows if r["target"] == target]
        if target in plans:
            actual = Counter(map(identity, tr))
            expected = Counter(map(identity, plans[target]["expected"]))
            integrity[target] = {"expected": sum(expected.values()), "observed": len(tr),
                "missing": list((expected-actual).elements()), "excess": list((actual-expected).elements()),
                "incomplete": sum(r.get("status") != "complete" for r in tr),
                "worker_failures": [v for v,w in plans[target]["workers"].items() if w["exit_code"]],
                "workers_finished": "finished_utc" in plans[target]}
        else:
            integrity[target] = {"observed": len(tr), "expected": None}
        out_rows = []
        for version in VERSIONS[family]:
            vr = [r for r in tr if r["version"] == version and r.get("status") == "complete"]
            case = "canonical" if version == "clean" else version
            predicted = pred.PREDICTED[(family, case)]
            cells = []
            for c in CHECKS:
                statuses = [r.get(c, {}).get("status") for r in vr]
                p = predicted.get(c if c != "c0" else "c0")
                agree = sum(s == p for s in statuses)
                summary[(target, version, c)] = {"n": len(statuses), "agree": agree, "predicted": p,
                                                 "observed": {s: statuses.count(s) for s in set(statuses)}}
                obs = ", ".join(f"{s} {statuses.count(s)}" for s in sorted(set(statuses), key=str))
                cells.append(f"{obs or '-'}" + ("" if agree == len(statuses) else f" (E1: {p})"))
            failed = sum(1 for r in tr if r["version"] == version and r.get("status") != "complete")
            out_rows.append([f"`{version}`", len(vr) + failed] + cells)
        md += [f"## {target} ({family})", "",
               "Cells: observed statuses over probes; when they differ from the E1 verdict for the same bug, the E1 "
               "verdict is given in brackets. The clean rows include every --settings variant.", "",
               table(["Version", "Probes"] + [LABEL[c] for c in CHECKS], out_rows), ""]
    write_json(args.out / "e2_integrity.json", integrity)
    md.extend(["## Probe accounting", "", table(["Target", "Requested", "Written", "Missing", "Excess", "Incomplete"],
               [[t, v.get("expected"), v["observed"], len(v.get("missing", [])), len(v.get("excess", [])),
                 v.get("incomplete")] for t, v in integrity.items()]), ""])
    (args.out / "e2_summary.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    (args.out / "e2_summary.json").write_text(json.dumps({"|".join(k): v for k, v in summary.items()}, indent=2))
    print("\n".join(md))
    if any(v.get("missing") or v.get("excess") or v.get("incomplete") or v.get("worker_failures")
           or v.get("workers_finished") is False for v in integrity.values()):
        raise SystemExit("Incomplete matrix; see e2_integrity.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "all"):
        p = sub.add_parser(name)
        p.add_argument("--target", choices=list(TARGET_FAMILY), required=True)
        if name == "probe":
            p.add_argument("--version", required=True)
        p.add_argument("--adapter", required=True, help="module:Class, importable from phase2/e2")
        p.add_argument("--targets-dir", type=pathlib.Path, default=HERE / "targets")
        p.add_argument("--out", type=pathlib.Path, required=True)
        p.add_argument("--seeds", type=int, default=10)
        p.add_argument("--device", default="cpu", help="cpu or cuda, e.g. cuda:0")
        p.add_argument("--settings", nargs="+", default=["{}"], help="JSON objects of library options")
        p.add_argument("--data-root", type=pathlib.Path, default=None)
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    {"probe": cmd_probe, "all": cmd_all, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
