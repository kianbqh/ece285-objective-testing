"""A2: generic step-0 unit tests that practitioners already use, run on the same 16 variants.

    python phase2/followup/baselines.py --out phase2/results/followup/<run-id>

The checks need no reference and no knowledge of the objective's structure:

- **init loss**: the loss at initialization is within a factor of 2 of the value an uninformative model gives
  under the declared objective (Karpathy, "A recipe for training neural networks"): D ln 2 for the VAE
  (logits near 0 and a posterior near the prior), and 1 for the epsilon-prediction DDPM (prediction near 0).
- **params change**: one Adam step changes every trainable parameter tensor (torchtest, "variables change").
- **overfit one batch**: with the probe batch, noise and timesteps held fixed, the candidate's own loss falls
  by at least half in a fixed number of Adam steps. The step count and threshold were set on the correct
  variants only; failures on correct variants are reported as false alarms.

A check "detects" a probe when it fails. float32, as a practitioner would run them.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import time

import torch

from common import (BETA, DDPM_PIXELS, FAMILIES, IMPLEMENTATIONS, cases, candidate, is_bug, load_dataset, probe,
                    rate, table, write)

SEED_BASE = 60000
SETTINGS = {"init_factor": 2.0, "adam_lr": 1e-3, "overfit_steps": 300, "overfit_drop": 0.5}
CHECKS = ("init_loss", "params_change", "overfit_one_batch")
LABEL = {"init_loss": "Init loss", "params_change": "Params change", "overfit_one_batch": "Overfit one batch"}


def expected_init_loss(family: str) -> float:
    return 784 * math.log(2.0) if family == "vae" else 1.0


def init_loss(p) -> dict:
    with torch.no_grad():
        loss = float(candidate(p)["loss"])
    exp = expected_init_loss(p["family"])
    f = SETTINGS["init_factor"]
    ok = math.isfinite(loss) and exp / f <= loss <= exp * f
    return {"status": "pass" if ok else "fail", "loss": loss, "expected": exp}


def params_change(p) -> dict:
    model = p["model"]
    trainable = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    before = {n: q.detach().clone() for n, q in trainable}
    opt = torch.optim.Adam([q for _, q in trainable], lr=SETTINGS["adam_lr"])
    opt.zero_grad(set_to_none=True)
    candidate(p)["loss"].backward()
    opt.step()
    unchanged = [n for n, q in trainable if torch.equal(before[n], q.detach())]
    with torch.no_grad():  # restore the probe point
        for n, q in trainable:
            q.copy_(before[n])
    return {"status": "fail" if unchanged else "pass", "unchanged": unchanged, "trainable": len(trainable)}


def overfit_one_batch(p) -> dict:
    model = p["model"]
    trainable = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.Adam(trainable, lr=SETTINGS["adam_lr"])
    model.train()
    first = last = None
    for _ in range(SETTINGS["overfit_steps"]):
        opt.zero_grad(set_to_none=True)
        loss = candidate(p)["loss"]
        value = float(loss.detach())
        if first is None:
            first = value
        if not math.isfinite(value):
            last = value
            break
        loss.backward()
        opt.step()
        last = value
    model.eval()
    ok = math.isfinite(last) and last <= first - SETTINGS["overfit_drop"] * abs(first)
    return {"status": "pass" if ok else "fail", "first": first, "last": last}


def run_probe(family, impl, case, seed, ds) -> dict:
    row = {"family": family, "impl": impl, "case": case, "seed": seed}
    for name, fn in (("init_loss", init_loss), ("params_change", params_change),
                     ("overfit_one_batch", overfit_one_batch)):
        p = probe(family, impl, case, seed, ds, dtype="float32")  # fresh probe point for every check
        try:
            row[name] = fn(p)
        except Exception as exc:  # a crash is a loud failure, and counts as detected
            row[name] = {"status": "fail", "error": repr(exc)}
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--overfit-steps", type=int, default=SETTINGS["overfit_steps"])
    ap.add_argument("--data-root", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    SETTINGS["overfit_steps"] = args.overfit_steps
    torch.set_num_threads(max(1, torch.get_num_threads()))
    start = time.perf_counter()
    rows = []
    for family in args.families:
        ds = load_dataset(family, args.data_root)
        for impl in IMPLEMENTATIONS:
            for case in cases(family):
                for k in range(args.seeds):
                    rows.append(run_probe(family, impl, case, SEED_BASE + k, ds))
            print(f"A2 {family} {impl} done ({time.perf_counter() - start:.0f}s)", flush=True)

    summary, md_rows = [], []
    for family in args.families:
        for case in cases(family):
            rr = [r for r in rows if r["family"] == family and r["case"] == case]
            entry = {"family": family, "case": case, "bug": is_bug(family, case), "probes": len(rr)}
            for c in CHECKS:
                entry[c] = sum(r[c]["status"] == "fail" for r in rr)
            summary.append(entry)
            md_rows.append([f"{family} `{case}`" + ("" if entry["bug"] else " (correct)"), len(rr)]
                           + [rate(entry[c], len(rr)) for c in CHECKS])
    bugs = [e for e in summary if e["bug"]]
    correct = [e for e in summary if not e["bug"]]
    totals = [[LABEL[c], sum(e[c] == e["probes"] for e in bugs),
               f"{sum(e[c] for e in correct)}/{sum(e['probes'] for e in correct)}"] for c in CHECKS]
    any_generic = [f"{e['family']} `{e['case']}`" for e in bugs if any(e[c] == e["probes"] for c in CHECKS)]
    md = [
        "# A2: generic step-0 unit tests on the catalog", "",
        f"{len(rows)} probes ({args.seeds} seeds x 2 implementations x 16 variants), float32. Cells count the probes on "
        f"which the check fails. Settings: init loss within {SETTINGS['init_factor']:g}x of the uninformative "
        f"value (VAE {expected_init_loss('vae'):.1f}, DDPM 1); one Adam step at lr {SETTINGS['adam_lr']:g} must change "
        f"every trainable tensor; {SETTINGS['overfit_steps']} Adam steps on one fixed batch must cut the own loss "
        f"by {SETTINGS['overfit_drop']:.0%}. VAE losses are at the declared beta {BETA}.", "",
        table(["Variant", "Probes"] + [LABEL[c] for c in CHECKS], md_rows), "",
        "## Totals", "",
        table(["Check", "Bugs caught on every probe (of 8)", "False alarms / correct probes"], totals), "",
        f"Bugs caught by at least one generic check on every probe: {', '.join(any_generic) or 'none'}.",
    ]
    write(args.out, "a2_generic_baselines", {"settings": SETTINGS, "seed_base": SEED_BASE, "summary": summary,
                                             "rows": rows, "seconds": time.perf_counter() - start}, "\n".join(md))


if __name__ == "__main__":
    main()
