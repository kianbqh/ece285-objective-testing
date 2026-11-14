"""A4: diagnosis. Read off which term of the loss is wrong from gradients at the probe point.

    python phase2/followup/diagnose.py --out phase2/results/followup/<run-id>

VAE. The parameter gradient of the candidate is fitted as g = a * grad R_ref + b * grad K_ref by least squares,
with R_ref and K_ref taken from the reference terms on the candidate's own outputs. The declared objective
gives (a, b) = (1, 0.7). Hand-derived expectations: beta_all (0.7, 0.7), kl_omitted (1, 0), kl_sign (1, -0.7),
detach_recon (0, 0.7).

DDPM. The gradient with respect to the network output, divided by the declared per-example weight and by
2/(B P), is fitted as c_pred * pred + c_eps * eps + c_x0 * x0 + c_1. The declared objective gives
(1, -1, 0, 0): the target is eps. target_x0 gives (1, 0, -1, 0), reduction_sum (P, -P, 0, 0) with P = 3072
pixels, target_bias (1, -1, 0, -0.1), and detach_pred a zero gradient.

The fit uses the same access as M (the candidate's outputs and the specification), not the reference loss
value. A probe is labelled with the pattern its coefficients match; a good fit that matches no pattern is
reported as "other" with the fitted coefficients, and a poor fit as "unexplained".
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import torch

from common import (BETA, DDPM_PIXELS, FAMILIES, IMPLEMENTATIONS, candidate, cases, is_bug, load_dataset, pred, probe,
                    ref, rules, table, vae, write)

SEED_BASE = 70000
FIT_TOL = 1e-6  # relative residual of the least-squares fit
COEF_TOL = 1e-4  # absolute tolerance when matching coefficients to a pattern (relative for large ones)
VAE_PATTERNS = {"correct": (1.0, BETA), "beta_all": (BETA, BETA), "kl_omitted": (1.0, 0.0),
                "kl_sign": (1.0, -BETA), "detach_recon": (0.0, BETA)}
DDPM_PATTERNS = {"correct": (1.0, -1.0, 0.0, 0.0), "target_x0": (1.0, 0.0, -1.0, 0.0),
                 "reduction_sum": (float(DDPM_PIXELS), -float(DDPM_PIXELS), 0.0, 0.0),
                 "target_bias": (1.0, -1.0, 0.0, -0.1)}


def flat_grad(loss, params):
    if not loss.requires_grad:  # e.g. K_ref with a frozen encoder: no dependence on the active parameters
        return torch.cat([torch.zeros_like(q).reshape(-1) for q in params])
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(q) if g is None else g).reshape(-1) for g, q in zip(gs, params)])


def lstsq(columns: list[torch.Tensor], target: torch.Tensor):
    A = torch.stack(columns, 1).double()
    y = target.double()
    sol = torch.linalg.lstsq(A, y.unsqueeze(1), driver="gelsd").solution.squeeze(1)
    resid = float((A @ sol - y).norm() / y.norm().clamp_min(1e-300))
    norms = A.norm(dim=0)
    return sol.tolist(), resid, norms.tolist(), float(torch.linalg.cond(A / norms.clamp_min(1e-300)))


def match(coefs, patterns, identified) -> str | None:
    for name, pat in patterns.items():
        ok = True
        for c, e, use in zip(coefs, pat, identified):
            if use and abs(c - e) > COEF_TOL * max(1.0, abs(e)):
                ok = False
        if ok:
            return name
    return None


def diagnose_vae(p) -> dict:
    model, x, noise = p["model"], p["x"], p["noise"]
    params = [q for q in model.parameters() if q.requires_grad]
    out = model(x, noise)
    loss = vae.objective_from_outputs(out, x, p["case"], beta=BETA)
    r_ref = ref.vae_reference_loss(out, x, 0.0)
    k_ref = rules.reference_kl(out["mu"], out["logvar"])
    g, g_r, g_k = flat_grad(loss, params), flat_grad(r_ref, params), flat_grad(k_ref, params)
    if float(g.norm()) == 0.0:
        return {"label": "no_gradient", "coefficients": None}
    k_identified = float(g_k.norm()) > 1e-8 * float(g_r.norm())
    cols = [g_r, g_k] if k_identified else [g_r]
    coefs, resid, norms, cond = lstsq(cols, g)
    if not k_identified:
        coefs = coefs + [float("nan")]
    if resid > FIT_TOL:
        label = "unexplained"
    else:
        label = match(coefs, VAE_PATTERNS, [True, k_identified]) or "other"
    return {"label": label, "coefficients": {"a_R": coefs[0], "b_K": coefs[1]}, "fit_residual": resid,
            "k_identified": k_identified, "condition": cond}


def diagnose_ddpm(p) -> dict:
    model, x, noise, w = p["model"], p["x"], p["noise"], p["weights"]
    outputs = []
    handle = model.register_forward_hook(lambda m, i, o: outputs.append(o))
    try:
        res = candidate(p)
    finally:
        handle.remove()
    grads = torch.autograd.grad(res["loss"], outputs, allow_unused=True)
    g = torch.cat([torch.zeros_like(o) if gr is None else gr for gr, o in zip(grads, outputs)])
    prediction = torch.cat([o.detach() for o in outputs])
    if float(g.abs().max()) == 0.0:  # the loss does not depend on the prediction: detach_pred's signature
        return {"label": "detach_pred", "coefficients": None, "no_gradient": True}
    b = x.shape[0]
    scale = 2.0 / (b * DDPM_PIXELS)
    y = (g / (w.reshape(-1, 1, 1, 1) * scale)).reshape(-1)
    cols = [prediction.reshape(-1), noise.reshape(-1), x.reshape(-1), torch.ones_like(y)]
    coefs, resid, norms, cond = lstsq(cols, y)
    label = "unexplained" if resid > FIT_TOL else (match(coefs, DDPM_PATTERNS, [True] * 4) or "other")
    return {"label": label, "coefficients": dict(zip(("c_pred", "c_eps", "c_x0", "c_1"), coefs)),
            "fit_residual": resid, "condition": cond}


def num(v: float) -> str:
    """Round to the coefficient tolerance so that 1e-16 prints as 0."""
    return "0" if abs(v) < COEF_TOL else f"{v:.4g}"


def truth(family, case) -> str:
    return case if is_bug(family, case) else "correct"


def describe(family, label, coefs) -> str:
    """Plain-language diagnosis a user would read."""
    if label == "no_gradient":
        return "no gradient reaches the parameters"
    if label == "detach_pred" and not coefs:
        return "no gradient reaches the prediction"
    if label == "unexplained":
        return "gradient is not a combination of the declared terms"
    if label == "error" or not coefs:
        return "diagnosis failed"
    if label == "correct":
        return "matches the declared objective"
    if family == "vae":
        a, b = coefs["a_R"], coefs["b_K"]
        parts = []
        if abs(a - 1) > COEF_TOL:
            parts.append(f"reconstruction weight {num(a)} (declared 1)")
        if b == b and abs(b - BETA) > COEF_TOL:
            parts.append(f"KL weight {num(b)} (declared {BETA:g})")
        if b != b:
            parts.append("KL weight not identifiable (no active encoder parameters)")
        return "; ".join(parts) or "matches the declared objective"
    c = coefs
    parts = []
    if abs(c["c_pred"] - 1) > COEF_TOL * max(1, abs(c["c_pred"])):
        parts.append(f"loss scaled by {num(c['c_pred'])}")
    tgt = {"eps": -c["c_eps"] / c["c_pred"], "x0": -c["c_x0"] / c["c_pred"], "const": -c["c_1"] / c["c_pred"]}
    if abs(tgt["eps"] - 1) > COEF_TOL or abs(tgt["x0"]) > COEF_TOL or abs(tgt["const"]) > COEF_TOL:
        terms = [f"{num(v)} {n}" if n else num(v) for n, v in (("eps", tgt["eps"]), ("x0", tgt["x0"]), ("", tgt["const"]))
                 if abs(v) > COEF_TOL]
        parts.append(f"target = {' + '.join(terms) or '0'} (declared eps)")
    return "; ".join(parts) or "matches the declared objective"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--data-root", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    start = time.perf_counter()
    rows = []
    for family in FAMILIES:
        ds = load_dataset(family, args.data_root)
        for impl in IMPLEMENTATIONS:
            for case in cases(family):
                for k in range(args.seeds):
                    p = probe(family, impl, case, SEED_BASE + k, ds, dtype="float64")
                    try:
                        d = diagnose_vae(p) if family == "vae" else diagnose_ddpm(p)
                    except Exception as exc:
                        d = {"label": "error", "coefficients": None, "error": repr(exc)}
                    d.update({"family": family, "impl": impl, "case": case, "seed": SEED_BASE + k,
                              "truth": truth(family, case)})
                    d["diagnosis"] = describe(family, d["label"], d.get("coefficients"))
                    rows.append(d)
        print(f"A4 {family} done ({time.perf_counter() - start:.0f}s)", flush=True)

    md = ["# A4: diagnosis from gradients at the probe point", "",
          f"{len(rows)} probes ({args.seeds} seeds x 2 implementations x 16 variants), float64, random init. "
          f"Fit tolerance {FIT_TOL:g} (relative residual); coefficient tolerance {COEF_TOL:g}.", ""]
    confusion = {}
    for family in FAMILIES:
        labels = ["correct"] + pred.CATALOG[family]["incorrect"]
        cols = labels + ["no_gradient", "other", "unexplained", "error"]  # extra columns only if they occur
        cols = [c for c in cols if c in labels or any(r["label"] == c for r in rows if r["family"] == family)]
        mat = {t: {c: 0 for c in cols} for t in labels}
        for r in rows:
            if r["family"] == family:
                mat[r["truth"]][r["label"] if r["label"] in cols else "other"] += 1
        confusion[family] = mat
        acc_n = sum(mat[t][t] for t in labels if t in mat[t])
        total = sum(sum(v.values()) for v in mat.values())
        md += [f"## {family.upper()}: confusion matrix (rows: true variant, columns: diagnosis)", "",
               table(["True \\ diagnosed"] + cols, [[t] + [mat[t][c] for c in cols] for t in labels]), "",
               f"Correctly labelled: {acc_n}/{total}.", ""]
        coef_rows = []
        for case in cases(family):
            rr = [r for r in rows if r["family"] == family and r["case"] == case and r.get("coefficients")]
            if rr:
                keys = list(rr[0]["coefficients"])
                mean = {k: float(np.nanmean([r["coefficients"][k] for r in rr])) for k in keys}
                coef_rows.append([f"`{case}`"] + [num(mean[k]) if mean[k] == mean[k] else "n/a" for k in keys]
                                 + [rr[0]["diagnosis"], f"{max(r['fit_residual'] for r in rr):.1e}"])
            else:
                zero = [r for r in rows if r["family"] == family and r["case"] == case]
                coef_rows.append([f"`{case}`"] + ["-"] * (2 if family == "vae" else 4)
                                 + [zero[0]["diagnosis"] if zero else "-", "-"])
        keys = ["a (R)", "b (K)"] if family == "vae" else ["c_pred", "c_eps", "c_x0", "c_1"]
        md += [f"Mean fitted coefficients and the diagnosis text for the first probe:", "",
               table(["Variant"] + keys + ["Diagnosis", "Max fit residual"], coef_rows), ""]
    write(args.out, "a4_diagnosis", {"seed_base": SEED_BASE, "fit_tol": FIT_TOL, "coef_tol": COEF_TOL,
                                      "confusion": confusion, "rows": rows,
                                      "seconds": time.perf_counter() - start}, "\n".join(md))


if __name__ == "__main__":
    main()
