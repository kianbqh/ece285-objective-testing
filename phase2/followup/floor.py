"""A3: detection floor. The smallest error each check detects, with weak versions of the catalog errors.

    python phase2/followup/floor.py --out phase2/results/followup/<run-id>

Each weak mutant has a size eps, and eps = 0 is the correct loss. The candidate is built from the catalog's
own forward pass (canonical model, implementations A and B), so only the objective changes.

VAE (declared R + 0.7K):
  kl_weight     R + 0.7 (1 + eps) K           a small version of kl_omitted / kl_sign
  beta_on_recon (1 + eps (beta - 1)) R + beta K  a small version of beta_all (eps = 1 is beta (R + K))
  recon_weight  (1 + eps) R + 0.7 K           a beta-independent error, invisible to C1 (Proposition 1c)
  loss_scale    (1 + eps) (R + 0.7 K)         a constant scale of the whole loss
DDPM (declared eps-MSE):
  target_mix   target (1 - eps) noise + eps x0     a small version of target_x0
  target_bias  target noise + eps                  a small version of target_bias (invisible to C1)
  loss_scale   (1 + eps) x loss                    a small version of reduction_sum

Checks: M, and C1 (decoder and encoder rules for the VAE, the fixed-x_t rule for the DDPM), at the E1 tolerances
for each dtype. The floor of a check is the smallest eps it detects on every probe.
"""
from __future__ import annotations

import argparse
import pathlib
import time

import torch

from common import (BETA, FAMILIES, IMPLEMENTATIONS, TOLERANCES, ddpm, load_dataset, probe, ref, rules, table,
                    vae, write)

SEED_BASE = 80000
EPSILONS = [0.0] + [10.0 ** -k for k in range(10, 0, -1)]  # 0, 1e-10 .. 1e-1
MUTANTS = {"vae": ("kl_weight", "beta_on_recon", "recon_weight", "loss_scale"), "ddpm": ("target_mix", "target_bias", "loss_scale")}


def vae_terms(model, x, noise):
    out = model(x, noise)
    r = vae.objective_from_outputs(out, x, "kl_omitted", beta=BETA)  # the catalog's own R
    k = vae.objective_from_outputs(out, x, "canonical", beta=1.0) - r  # the catalog's own K
    return out, r, k


def vae_mutant(kind, eps, beta, r, k):
    if kind == "kl_weight":
        return r + beta * (1 + eps) * k
    if kind == "beta_on_recon":
        return (1 + eps * (beta - 1)) * r + beta * k
    if kind == "recon_weight":
        return (1 + eps) * r + beta * k
    return (1 + eps) * (r + beta * k)


def ddpm_mutant_call(model, kind, eps):
    def call(x0, noise, t):
        a, s = ddpm.schedule(t, dtype=x0.dtype, device=x0.device)
        xt = a * x0 + s * noise
        prediction = model(xt, t)
        target = noise
        if kind == "target_mix":
            target = (1 - eps) * noise + eps * x0
        elif kind == "target_bias":
            target = noise + eps
        loss = (prediction - target).square().flatten(1).mean(1).mean()
        if kind == "loss_scale":
            loss = (1 + eps) * loss
        return {"loss": loss, "prediction": prediction, "xt": xt}
    return call


def checks(p, kind, eps, tol) -> dict:
    model, x, noise = p["model"], p["x"], p["noise"]
    params = [q for q in model.parameters() if q.requires_grad]
    rt = {"atol": tol["atol"], "rtol": tol["rtol"]}
    if p["family"] == "vae":
        out, r, k = vae_terms(model, x, noise)
        m = ref.compare_loss_and_gradients(vae_mutant(kind, eps, BETA, r, k), ref.vae_reference_loss(out, x, BETA),
                                           params, **rt)["status"]

        def loss_at(b):
            _, rr, kk = vae_terms(model, x, noise)
            return vae_mutant(kind, eps, b, rr, kk)

        def forward_at(b):
            o, rr, kk = vae_terms(model, x, noise)
            return {"loss": vae_mutant(kind, eps, b, rr, kk), "outputs": o}

        dec = rules.vae_decoder_rule(loss_at, vae.decoder_parameters(model), **rt)["status"]
        enc = rules.vae_encoder_rule(forward_at, vae.encoder_parameters(model), **rt)["status"]
        c1 = rules.aggregate([dec, enc])
        return {"M": m, "C1": c1, "decoder_rule": dec, "encoder_rule": enc}
    call = ddpm_mutant_call(model, kind, eps)
    first = call(x, noise, p["t"])
    m = ref.compare_loss_and_gradients(first["loss"], ref.ddpm_reference_loss(first["prediction"], noise, p["t"],
                                                                              p["weights"]), params, **rt)["status"]
    c1 = rules.ddpm_fixed_xt_rule(call, x, noise, p["t"], params, p["weights"], delta_seed=p["seed"] + 2000,
                                  input_tol=tol["input_tol"], **rt)["status"]
    return {"M": m, "C1": c1}


def floor(rows, family, kind, dtype, check):
    """Smallest eps > 0 detected on every probe, and on any probe; and whether eps = 0 ever alarms."""
    by_eps = {}
    for r in rows:
        if (r["family"], r["mutant"], r["dtype"]) == (family, kind, dtype):
            by_eps.setdefault(r["eps"], []).append(r[check] == "fail")
    every = [e for e, v in sorted(by_eps.items()) if e > 0 and all(v)]
    some = [e for e, v in sorted(by_eps.items()) if e > 0 and any(v)]
    # The floor must hold for every larger eps too.
    sizes = sorted(e for e in by_eps if e > 0)
    stable = next((e for i, e in enumerate(sizes) if all(all(by_eps[s]) for s in sizes[i:])), None)
    return {"every": stable, "first_any": some[0] if some else None,
            "false_alarm_at_zero": sum(by_eps.get(0.0, [])), "probes_per_eps": len(by_eps.get(0.0, []))}


def fmt(e):
    return "never" if e is None else f"{e:.0e}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--dtypes", nargs="+", default=["float64", "float32"])
    ap.add_argument("--data-root", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    start = time.perf_counter()
    rows = []
    for family in FAMILIES:
        ds = load_dataset(family, args.data_root)
        for dtype in args.dtypes:
            for impl in IMPLEMENTATIONS:
                for k in range(args.seeds):
                    for kind in MUTANTS[family]:
                        for eps in EPSILONS:
                            p = probe(family, impl, "canonical", SEED_BASE + k, ds, dtype=dtype)
                            try:
                                res = checks(p, kind, eps, TOLERANCES[dtype])
                            except Exception as exc:
                                res = {"M": "error", "C1": "error", "error": repr(exc)}
                            rows.append({"family": family, "dtype": dtype, "impl": impl, "seed": SEED_BASE + k,
                                         "mutant": kind, "eps": eps, **res})
            print(f"A3 {family} {dtype} done ({time.perf_counter() - start:.0f}s)", flush=True)

    floors, md_rows = [], []
    for family in FAMILIES:
        for kind in MUTANTS[family]:
            for dtype in args.dtypes:
                cells = []
                for check in ("M", "C1"):
                    f = floor(rows, family, kind, dtype, check)
                    floors.append({"family": family, "mutant": kind, "dtype": dtype, "check": check, **f})
                    cells.append(f"{fmt(f['every'])} ({f['false_alarm_at_zero']}/{f['probes_per_eps']} at 0)")
                md_rows.append([f"{family} `{kind}`", dtype] + cells)
    md = ["# A3: detection floor with weak mutants", "",
          f"{args.seeds} seeds x 2 implementations per cell, canonical model at random init, eps in "
          f"{{0, 1e-10, ..., 1e-1}}. Tolerances as in E1: float64 atol 1e-7 / rtol 1e-5, float32 1e-5 / 1e-3 "
          f"(input tolerance 1e-5). Each cell is the smallest eps from which the check fails on every probe for "
          f"every larger eps, with the alarms at eps = 0 (false alarms) in brackets.", "",
          table(["Mutant", "dtype", "M floor", "C1 floor"], md_rows), "",
          "For comparison, E3 trains the correct loss at beta = 0.3 and 1.0, i.e. KL-weight errors of about 57% "
          "and 43%, and reports how much those change the trained model."]
    write(args.out, "a3_detection_floor", {"seed_base": SEED_BASE, "epsilons": EPSILONS, "floors": floors,
                                           "rows": rows, "seconds": time.perf_counter() - start}, "\n".join(md))


if __name__ == "__main__":
    main()
