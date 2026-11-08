"""E1 (coverage): run S, M, C0, the encoder rule, and C1 on the 16-variant catalog.

Midterm report, Section 5: both local implementations (A, B), seeds 17/29/43,
float64, batch 4, t = (25, 75, 125, 175), eval mode, all noise supplied by the
caller. Every check is scored against the predictions in Table 1.

    python phase2/e1/run_e1.py --run-id e1_cuda_20261114_01
    python phase2/e1/run_e1.py --resummarize phase2/results/e1/<run-id>

Outputs go to phase2/results/e1/<run-id>/ (git-ignored):
    run_manifest.json   environment, git commit, source hashes, settings
    e1.jsonl            one row per (family, implementation, case, seed)
    e1.csv              flat status table
    summary.json        counts, per-case statuses, prediction mismatches, ablation
    coverage_table.md   observed version of Table 1
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from typing import Any, Callable

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
PILOT = REPO / "pilot-week1"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(PILOT))

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ddpm_models as ddpm  # noqa: E402  (pilot candidates, frozen)
import math_baselines as ref  # noqa: E402  (pilot reference M, frozen)
import vae_models as vae  # noqa: E402  (pilot candidates, frozen)
import predictions as pred  # noqa: E402
import rules  # noqa: E402

SEEDS = (17, 29, 43)
IMPLEMENTATIONS = ("a", "b")
FAMILIES = ("vae", "ddpm")
TIMESTEPS = (25, 75, 125, 175)
BATCH = 4
VAE_BETA = 0.7
M_ATOL, M_RTOL = 1e-7, 1e-5
GRADCHECK = {"eps": 1e-6, "atol": 1e-4, "rtol": 1e-3, "directions": 8}
S_FINITE_MIN_NORM = 1e-12


# ---------------------------------------------------------------- data

def load_dataset(family: str, data_root: pathlib.Path):
    if family == "vae":
        from torchvision.datasets import MNIST
        from torchvision.transforms import ToTensor
        return MNIST(str(data_root), train=True, download=False, transform=ToTensor())
    mirror = data_root / "cifar10_pilot.npz"
    if mirror.exists():
        with np.load(mirror, allow_pickle=False) as arr:
            return torch.from_numpy(arr["images"].copy()).permute(0, 3, 1, 2).float() / 255.0
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor
    return CIFAR10(str(data_root), train=True, download=False, transform=ToTensor())


@dataclass(frozen=True)
class ProbeConfig:
    """Everything that defines one probe besides (family, impl, case, seed).

    The defaults are the E1 settings of the midterm report; ``sweep_e1.py``
    varies them.
    """
    batch: int = BATCH
    timesteps: tuple[int, ...] | str = TIMESTEPS  # a tuple (tiled to the batch) or "random"
    betas: tuple[float, float] = (rules.BETA_1, rules.BETA_2)
    delta_scale: float = rules.DDPM_DELTA_SCALE
    dtype: str = "float64"
    tf32: bool = False
    gradcheck: bool = True
    images: str = "pilot"  # "pilot": indices (seed % 50) * 4 ..; "random": seeded draw
    state: str = "init"  # "init" = seeded random init, else a checkpoint name
    rule_atol: float = rules.ATOL
    rule_rtol: float = rules.RTOL
    input_tol: float = rules.DDPM_INPUT_TOL
    m_atol: float = M_ATOL
    m_rtol: float = M_RTOL

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["timesteps"] = list(self.timesteps) if isinstance(self.timesteps, tuple) else self.timesteps
        d["betas"] = list(self.betas)
        return d


DEFAULT_CONFIG = ProbeConfig()

# Tolerance pairs scored for M inside each probe (the rule records are rescored offline).
M_TOLERANCE_GRID = ((1e-9, 1e-7), (1e-7, 1e-5), (1e-5, 1e-3), (1e-4, 1e-2), (1e-3, 1e-1))


def probe_images(ds, family: str, seed: int, cfg: ProbeConfig = DEFAULT_CONFIG) -> torch.Tensor:
    if cfg.images == "pilot":
        if cfg.batch != BATCH:
            raise ValueError("pilot image selection is defined for batch 4 only")
        start = (seed % 50) * BATCH  # same selection as the pilot
        idx = list(range(start, start + BATCH))
    elif cfg.images == "random":
        gen = torch.Generator().manual_seed(seed + 3000)
        idx = torch.randperm(len(ds), generator=gen)[:cfg.batch].tolist()
    else:
        raise ValueError(f"unknown image selection {cfg.images!r}")
    x = torch.stack([ds[i] if isinstance(ds, torch.Tensor) else ds[i][0] for i in idx])
    return x if family == "vae" else x * 2 - 1


def probe_timesteps(cfg: ProbeConfig, seed: int, device: torch.device) -> torch.Tensor:
    if cfg.timesteps == "random":
        gen = torch.Generator().manual_seed(seed + 4000)
        t = torch.randint(0, 1000, (cfg.batch,), generator=gen)
    else:
        t = torch.tensor([cfg.timesteps[i % len(cfg.timesteps)] for i in range(cfg.batch)])
    return t.to(device=device, dtype=torch.long)


def m_tolerance_grid(candidate_loss: torch.Tensor, reference_loss: torch.Tensor, params) -> dict[str, str]:
    """M's decision at several (atol, rtol) pairs from one pair of gradient evaluations."""
    active = rules.active_parameters(params)
    if not active:
        return {f"{a:g},{r:g}": "inconclusive" for a, r in M_TOLERANCE_GRID}
    gc_ = rules.gradients(candidate_loss, active)
    gr_ = rules.gradients(reference_loss, active)
    connected = reference_loss.requires_grad and any(bool((g != 0).any()) for g in gr_)
    lc, lr = float(candidate_loss.detach()), float(reference_loss.detach())
    out = {}
    for a, r in M_TOLERANCE_GRID:
        if not connected:
            out[f"{a:g},{r:g}"] = "inconclusive"
            continue
        ok = abs(lc - lr) <= a + r * abs(lr)
        ok = ok and all(bool(((c - g).abs() <= a + r * g.abs()).all()) for c, g in zip(gc_, gr_))
        out[f"{a:g},{r:g}"] = "pass" if ok else "fail"
    return out


# ---------------------------------------------------------------- S checks

def s_finite(loss: torch.Tensor, params) -> dict[str, Any]:
    active = rules.active_parameters(params)
    gs = rules.gradients(loss, active)
    finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all()) for g in gs)
    norm = rules.l2(rules.flatten(gs)) if gs else 0.0
    ok = finite and norm > S_FINITE_MIN_NORM
    return {"status": "pass" if ok else "fail", "loss": float(loss.detach()),
            "finite": finite, "gradient_l2": norm, "active_tensors": len(active)}


class _FunctionalProxy:
    def __init__(self, model, mapping):
        self.model, self.mapping = model, mapping

    def __call__(self, *args, **kwargs):
        return torch.func.functional_call(self.model, self.mapping, args, kwargs)


def s_gradcheck(model, candidate: Callable, seed: int) -> dict[str, Any]:
    """gradcheck on c -> L(theta0 + D^T c), D in {+-1}^{8 x P}, as in the pilot."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    base = torch.cat([p.detach().reshape(-1) for _, p in named]).clone()
    gen = torch.Generator(device=base.device).manual_seed(seed + 1000)
    k = GRADCHECK["directions"]
    directions = torch.randint(0, 2, (k, base.numel()), device=base.device,
                               generator=gen).to(base.dtype) * 2 - 1
    coeff = torch.zeros(k, device=base.device, dtype=base.dtype, requires_grad=True)

    def fn(c):
        vector = base + c @ directions
        mapping, offset = {}, 0
        for n, p in named:
            mapping[n] = vector[offset:offset + p.numel()].view_as(p)
            offset += p.numel()
        return candidate(_FunctionalProxy(model, mapping))["loss"]

    ok = torch.autograd.gradcheck(fn, (coeff,), eps=GRADCHECK["eps"], atol=GRADCHECK["atol"],
                                  rtol=GRADCHECK["rtol"], fast_mode=False, raise_exception=False)
    return {"status": "pass" if ok else "fail", "directions": k,
            "active_scalars": int(base.numel())}


# ---------------------------------------------------------------- one probe

def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(device, fn):
    _sync(device)
    start = time.perf_counter()
    try:
        out = fn()
    except Exception as exc:
        out = {"status": "execution_failure", "error": repr(exc),
               "traceback": traceback.format_exc()}
    _sync(device)
    return out, time.perf_counter() - start


def evaluate(family: str, impl: str, case: str, label: str, seed: int, ds,
             device: torch.device, cfg: ProbeConfig = DEFAULT_CONFIG,
             state_dict: dict | None = None) -> dict[str, Any]:
    """One probe. ``state_dict`` (float tensors) replaces the seeded init when given."""
    mod = vae if family == "vae" else ddpm
    dtype = {"float64": torch.float64, "float32": torch.float32}[cfg.dtype]
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = mod.build_model(impl)
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model = model.to(device=device, dtype=dtype).eval()
    mod.configure_case(model, case)
    params = list(model.parameters())
    x = probe_images(ds, family, seed, cfg).to(device=device, dtype=dtype)
    t = probe_timesteps(cfg, seed, device)
    b1, b2 = cfg.betas
    if family == "vae":
        noise = torch.randn(cfg.batch, vae.LATENT_DIM, device=device, dtype=dtype)
        candidate = lambda m: vae.candidate_loss(m, x, noise, case, beta=VAE_BETA)
    else:
        noise = torch.randn_like(x)
        candidate = lambda m: ddpm.candidate_loss(m, x, noise, t, case)
        # Declared weights from the specification, not from the candidate helper.
        weights = (0.5 + t.to(dtype) / 999.0) if case == "weighted_mse" else torch.ones(
            cfg.batch, device=device, dtype=dtype)

    row: dict[str, Any] = {
        "family": family, "implementation": impl.upper(), "case": case, "label": label,
        "seed": seed, "device": str(device), "dtype": cfg.dtype, "state": cfg.state,
        "timesteps_used": t.tolist() if family == "ddpm" else None,
        "parameter_count": sum(p.numel() for p in params),
        "active_parameter_count": sum(p.numel() for p in params if p.requires_grad),
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    row["s_finite"], row["s_finite_seconds"] = _timed(device, lambda: s_finite(candidate(model)["loss"], params))
    if cfg.gradcheck:
        row["s_gradcheck"], row["s_gradcheck_seconds"] = _timed(device, lambda: s_gradcheck(model, candidate, seed))
    else:
        row["s_gradcheck"] = {"status": "skipped"}

    def m_check():
        current = candidate(model)
        if family == "vae":
            target = ref.vae_reference_loss(current["outputs"], x, VAE_BETA)
        else:
            target = ref.ddpm_reference_loss(current["prediction"], noise, t, weights)
        out = ref.compare_loss_and_gradients(current["loss"], target, params,
                                             atol=cfg.m_atol, rtol=cfg.m_rtol)
        out.pop("gradient_details", None)
        out["tolerance_grid"] = m_tolerance_grid(current["loss"], target, params)
        return out
    row["m_reference"], row["m_reference_seconds"] = _timed(device, m_check)

    tol = {"atol": cfg.rule_atol, "rtol": cfg.rule_rtol}
    if family == "vae":
        dec, row["decoder_rule_seconds"] = _timed(device, lambda: rules.vae_decoder_rule(
            lambda b: vae.candidate_loss(model, x, noise, case, b)["loss"],
            vae.decoder_parameters(model), b1, b2, **tol))
        enc, row["encoder_rule_seconds"] = _timed(device, lambda: rules.vae_encoder_rule(
            lambda b: vae.candidate_loss(model, x, noise, case, b),
            vae.encoder_parameters(model), b1, b2, **tol))
        row["decoder_rule"], row["encoder_rule"] = dec, enc
        c0_status = dec.get("raw_status", dec["status"])
        c1_rules = [dec["status"], enc["status"]]
    else:
        dd, row["ddpm_rule_seconds"] = _timed(device, lambda: rules.ddpm_fixed_xt_rule(
            lambda xx, ee, tt: ddpm.candidate_loss(model, xx, ee, tt, case),
            x, noise, t, params, weights, delta_seed=seed + 2000,
            input_tol=cfg.input_tol, delta_scale=cfg.delta_scale, **tol))
        row["ddpm_rule"] = dd
        row["encoder_rule"] = {"status": rules.NOT_APPLICABLE, "reason": "ddpm_family"}
        c0_status = dd.get("raw_status", dd["status"])
        c1_rules = [dd["status"]]

    # C0 = pilot rules without power checks; C1 = power-checked rules + encoder rule.
    row["c0"] = {"status": c0_status}
    row["c1"] = {"status": rules.aggregate(c1_rules), "rule_statuses": c1_rules}
    if device.type == "cuda":
        row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    row["status"] = "complete"
    del model, params, candidate, x, noise
    return row


# ---------------------------------------------------------------- summary

SYMBOL = {"fail": "✓", "pass": "--", "not_applicable": "n/a", "insufficient_evidence": "IE",
          "pass_with_gaps": "IE", "inconclusive": "inc", "execution_failure": "err"}


def status_of(row: dict, method: str) -> str:
    value = row.get(method)
    return value.get("status", "missing") if isinstance(value, dict) else "missing"


def summarize(rows: list[dict]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "evaluations": len(rows),
        "row_errors": sum(r.get("status") != "complete" for r in rows),
        "note": ("Two local implementations sharing loss code; seeds and implementations are "
                 "repeated probes of 16 variants, not independent errors."),
        "counts": {}, "cases": [], "mismatches": [], "ablation": {},
    }
    for method in pred.METHODS:
        summary["counts"][method] = {}
        for label in ("correct", "incorrect"):
            statuses = [status_of(r, method) for r in rows if r["label"] == label]
            summary["counts"][method][label] = {s: statuses.count(s) for s in sorted(set(statuses))}

    for family in FAMILIES:
        for label in ("incorrect", "correct"):
            for case in pred.CATALOG[family][label]:
                rr = [r for r in rows if r["family"] == family and r["case"] == case]
                if not rr:
                    continue
                expected = pred.PREDICTED[(family, case)]
                entry = {"family": family, "case": case, "label": label, "probes": len(rr),
                         "statuses": {}, "predicted": expected, "matches": {}}
                for method in pred.METHODS:
                    observed = [status_of(r, method) for r in rr]
                    entry["statuses"][method] = {s: observed.count(s) for s in sorted(set(observed))}
                    match = all(s == expected[method] for s in observed)
                    entry["matches"][method] = match
                    if not match:
                        summary["mismatches"].append({
                            "family": family, "case": case, "method": method,
                            "predicted": expected[method], "observed": entry["statuses"][method],
                            "probes": [{"implementation": r["implementation"], "seed": r["seed"],
                                        "status": status_of(r, method)} for r in rr
                                       if status_of(r, method) != expected[method]],
                        })
                summary["cases"].append(entry)

    # Ablation (C0 vs encoder rule alone vs C1) and the same view for S and M.
    for method in pred.METHODS:
        detected, partial, missed, gaps, false_alarms = [], [], [], [], []
        incorrect_na, correct_applicable = [], []
        for entry in summary["cases"]:
            st = entry["statuses"][method]
            n = entry["probes"]
            name = f'{entry["family"]}/{entry["case"]}'
            if st.get("not_applicable", 0) == n:
                # The check does not apply (e.g. the encoder rule on DDPM): neither a miss nor a gap.
                if entry["label"] == "incorrect":
                    incorrect_na.append(name)
                continue
            if entry["label"] == "correct":
                correct_applicable.append(name)
            if entry["label"] == "incorrect":
                fails = st.get("fail", 0)
                if fails == n:
                    detected.append(name)
                elif fails > 0:
                    partial.append(name)
                elif st.get("pass", 0) == n:
                    missed.append(name)
                else:
                    gaps.append(name)
            elif st.get("fail", 0) > 0:
                false_alarms.append(name)
        summary["ablation"][method] = {
            "incorrect_detected_all_probes": detected, "incorrect_detected_some_probes": partial,
            "incorrect_missed": missed, "incorrect_no_verdict": gaps,
            "incorrect_not_applicable": incorrect_na,
            "correct_applicable": correct_applicable,
            "correct_with_false_alarm": false_alarms,
        }
    summary["all_predictions_matched"] = not summary["mismatches"]
    return summary


def _cell(entry: dict, method: str) -> str:
    st, n = entry["statuses"][method], entry["probes"]
    if len(st) == 1:
        text = SYMBOL.get(next(iter(st)), next(iter(st)))
    else:
        text = " ".join(f"{SYMBOL.get(s, s)}:{c}" for s, c in st.items())
    if not entry["matches"][method]:
        text += f" (pred {SYMBOL.get(entry['predicted'][method], entry['predicted'][method])})"
    return text


def coverage_markdown(summary: dict) -> str:
    head = ["Variant", "Label"] + [pred.METHOD_LABELS[m] for m in pred.METHODS]
    lines = ["# E1 observed coverage", "",
             f"{summary['evaluations']} evaluations. ✓ = fail on every probe (detected), "
             "-- = pass on every probe (a miss for incorrect variants, no false alarm for correct ones), "
             "IE = insufficient evidence / pass with gaps, "
             "n/a = not applicable. Mixed cells give counts per status; "
             "'(pred X)' marks a cell that differs from Table 1.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for entry in summary["cases"]:
        cells = [f'{entry["family"].upper()} `{entry["case"]}`', entry["label"]]
        cells += [_cell(entry, m) for m in pred.METHODS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Ablation", "",
              "Incorrect variants are counted out of those where the check applies; a variant is detected when "
              "every probe fails, and 'No verdict' means insufficient evidence, pass with gaps, inconclusive, "
              "or execution failure. False alarms count correct variants with any failing probe.", "",
              "| Method | Applies to (incorrect) | Detected | Some probes | Missed | No verdict | Not applicable "
              "| False alarms / correct applicable |", "|---|---|---|---|---|---|---|---|"]
    for m in pred.METHODS:
        a = summary["ablation"][m]
        applies = (len(a["incorrect_detected_all_probes"]) + len(a["incorrect_detected_some_probes"])
                   + len(a["incorrect_missed"]) + len(a["incorrect_no_verdict"]))
        lines.append(f"| {pred.METHOD_LABELS[m]} | {applies} | {len(a['incorrect_detected_all_probes'])} | "
                     f"{len(a['incorrect_detected_some_probes'])} | {len(a['incorrect_missed'])} | "
                     f"{len(a['incorrect_no_verdict'])} | {len(a['incorrect_not_applicable'])} | "
                     f"{len(a['correct_with_false_alarm'])} / {len(a['correct_applicable'])} |")
    lines += ["", f"All predictions matched: **{summary['all_predictions_matched']}** "
              f"({len(summary['mismatches'])} mismatched cells)."]
    return "\n".join(lines) + "\n"


CSV_METHODS = ["s_finite", "s_gradcheck", "m_reference", "decoder_rule", "encoder_rule",
               "ddpm_rule", "c0", "c1"]


def write_outputs(outdir: pathlib.Path, rows: list[dict]) -> dict:
    summary = summarize(rows)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (outdir / "coverage_table.md").write_text(coverage_markdown(summary), encoding="utf-8")
    cols = ["family", "implementation", "case", "label", "seed", "status"] + CSV_METHODS + ["peak_allocated_bytes"]
    with (outdir / "e1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (r[c].get("status") if isinstance(r.get(c), dict) else r.get(c)) for c in cols})
    return summary


# ---------------------------------------------------------------- main

def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def manifest(args, device: torch.device) -> dict:
    sources = [HERE / "run_e1.py", HERE / "rules.py", HERE / "predictions.py",
               PILOT / "vae_models.py", PILOT / "ddpm_models.py", PILOT / "math_baselines.py"]
    return {
        "experiment": "E1 coverage (midterm Section 5)",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": {k: (str(v) if isinstance(v, pathlib.Path) else v) for k, v in vars(args).items()},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "settings": {"seeds": SEEDS, "implementations": IMPLEMENTATIONS, "timesteps": TIMESTEPS,
                     "batch": BATCH, "vae_beta": VAE_BETA, "rule_atol": rules.ATOL,
                     "rule_rtol": rules.RTOL, "betas": [rules.BETA_1, rules.BETA_2],
                     "m_atol": M_ATOL, "m_rtol": M_RTOL, "gradcheck": GRADCHECK,
                     "ddpm_delta_scale": rules.DDPM_DELTA_SCALE, "delta_seed": "seed + 2000",
                     "gradcheck_direction_seed": "seed + 1000"},
        "source_sha256": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", default=time.strftime("e1_%Y%m%d_%H%M%S"))
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, or cpu (cpu for smoke tests only)")
    parser.add_argument("--family", choices=FAMILIES, action="append", help="restrict families (repeatable)")
    parser.add_argument("--implementation", choices=["a", "b"], action="append")
    parser.add_argument("--seed", type=int, action="append", help="restrict seeds (repeatable)")
    parser.add_argument("--case", action="append", help="restrict cases (repeatable)")
    parser.add_argument("--data-root", type=pathlib.Path, default=PILOT / "data")
    parser.add_argument("--out-root", type=pathlib.Path, default=REPO / "phase2" / "results" / "e1")
    parser.add_argument("--resummarize", type=pathlib.Path, help="rebuild summary files from an existing e1.jsonl")
    args = parser.parse_args()

    if args.resummarize:
        rows = [json.loads(l) for l in (args.resummarize / "e1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        summary = write_outputs(args.resummarize, rows)
        print(coverage_markdown(summary))
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit("CUDA is not available; pass --device cpu for a smoke test.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    outdir = args.out_root / args.run_id
    outdir.mkdir(parents=True, exist_ok=False)
    (outdir / "run_manifest.json").write_text(json.dumps(manifest(args, device), indent=2), encoding="utf-8")

    families = args.family or list(FAMILIES)
    impls = args.implementation or list(IMPLEMENTATIONS)
    seeds = args.seed or list(SEEDS)
    rows: list[dict] = []
    with (outdir / "e1.jsonl").open("w", encoding="utf-8") as log:
        for family in families:
            ds = load_dataset(family, args.data_root)
            for impl in impls:
                for label in ("correct", "incorrect"):
                    for case in pred.CATALOG[family][label]:
                        if args.case and case not in args.case:
                            continue
                        for seed in seeds:
                            try:
                                row = evaluate(family, impl, case, label, seed, ds, device)
                            except Exception as exc:
                                row = {"family": family, "implementation": impl.upper(), "case": case,
                                       "label": label, "seed": seed, "status": "error",
                                       "error": repr(exc), "traceback": traceback.format_exc()}
                            rows.append(row)
                            log.write(json.dumps(row) + "\n")
                            log.flush()
                            brief = {m: status_of(row, m) for m in pred.METHODS}
                            print(f"{family:4s} {impl.upper()} {case:22s} seed={seed:2d} {row['status']:8s} "
                                  + " ".join(f"{k}={v}" for k, v in brief.items()), flush=True)
            del ds
            gc.collect()

    summary = write_outputs(outdir, rows)
    (outdir / "COMPLETED.json").write_text(json.dumps({
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evaluations": len(rows), "row_errors": summary["row_errors"],
        "all_predictions_matched": summary["all_predictions_matched"]}, indent=2), encoding="utf-8")
    print(coverage_markdown(summary))
    print("RUN_FINISHED", outdir, flush=True)


if __name__ == "__main__":
    main()
