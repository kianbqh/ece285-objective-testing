"""C2: run-time cost of each check, in seconds and in training steps of the same model.

    python phase2/followup/cost.py --out phase2/results/followup/<run-id>

For each family and implementation, times S-finite, S-grad, M, the decoder and encoder rules (VAE) or the
fixed-x_t rule (DDPM), and C1, on the E1 probe (batch 4, float64), and one Adam training step of the same model
at batch 64 in float32. Medians over repeats, after one warm-up. Also re-reads the per-check timings stored in
the E1 and sweep rows (CUDA, batch 4) when they are available.
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import statistics
import time

import torch

from common import (BETA, FAMILIES, IMPLEMENTATIONS, candidate, ddpm, load_dataset, probe, ref, rules, run_e1,
                    table, vae, write)

SEED = 99000


def timeit(fn, repeats):
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def check_fns(p):
    model, x, noise, t = p["model"], p["x"], p["noise"], p["t"]
    params = [q for q in model.parameters() if q.requires_grad]
    fns = {"S-finite": lambda: run_e1.s_finite(candidate(p)["loss"], params),
           "S-grad": lambda: run_e1.s_gradcheck(model, lambda m: candidate(p, m), p["seed"])}
    if p["family"] == "vae":
        def m():
            cur = candidate(p)
            return ref.compare_loss_and_gradients(cur["loss"], ref.vae_reference_loss(cur["outputs"], x, BETA), params)
        dec = lambda: rules.vae_decoder_rule(lambda b: vae.candidate_loss(model, x, noise, "canonical", b)["loss"],
                                             vae.decoder_parameters(model))
        enc = lambda: rules.vae_encoder_rule(lambda b: vae.candidate_loss(model, x, noise, "canonical", b),
                                             vae.encoder_parameters(model))
        fns.update({"M": m, "Decoder rule": dec, "Encoder rule": enc, "C1": lambda: (dec(), enc())})
    else:
        def m():
            cur = candidate(p)
            return ref.compare_loss_and_gradients(cur["loss"], ref.ddpm_reference_loss(cur["prediction"], noise, t,
                                                                                         p["weights"]), params)
        rule = lambda: rules.ddpm_fixed_xt_rule(lambda a, b, c: ddpm.candidate_loss(model, a, b, c, "canonical"),
                                                x, noise, t, params, p["weights"], delta_seed=p["seed"] + 2000)
        fns.update({"M": m, "Fixed-x_t rule": rule, "C1": rule})
    return fns


def train_step_time(family, impl, ds, repeats):
    torch.manual_seed(SEED)
    mod = vae if family == "vae" else ddpm
    model = mod.build_model(impl).float().train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    cfg = run_e1.ProbeConfig(batch=64, images="random", timesteps="random", gradcheck=False)
    x = run_e1.probe_images(ds, family, SEED, cfg).float()
    t = run_e1.probe_timesteps(cfg, SEED, torch.device("cpu"))
    noise = torch.randn(64, vae.LATENT_DIM) if family == "vae" else torch.randn_like(x)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = (vae.candidate_loss(model, x, noise, "canonical") if family == "vae"
                else ddpm.candidate_loss(model, x, noise, t, "canonical"))["loss"]
        loss.backward()
        opt.step()
    return timeit(step, repeats)


def gpu_timings(patterns):
    keys = {"s_finite_seconds": "S-finite", "s_gradcheck_seconds": "S-grad", "m_reference_seconds": "M",
            "decoder_rule_seconds": "Decoder rule", "encoder_rule_seconds": "Encoder rule",
            "ddpm_rule_seconds": "Fixed-x_t rule"}
    acc = {}
    for pat in patterns:
        for path in glob.glob(pat):
            for line in pathlib.Path(path).read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status") != "complete" or r.get("sub", "L1") != "L1" or r.get("case") != "canonical":
                    continue
                for k, label in keys.items():
                    if isinstance(r.get(k), (int, float)):
                        acc.setdefault((r["family"], r["implementation"], label), []).append(r[k])
    return {k: statistics.median(v) for k, v in acc.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--data-root", type=pathlib.Path, default=None)
    ap.add_argument("--e1", nargs="*", default=["phase2/results/e1/*/e1.jsonl",
                                                "phase2/results/e1_sweep/sweep_01/sweep*.jsonl"])
    args = ap.parse_args(argv)
    start = time.perf_counter()
    rows, records = [], []
    for family in FAMILIES:
        ds = load_dataset(family, args.data_root)
        for impl in IMPLEMENTATIONS:
            step = train_step_time(family, impl, ds, args.repeats)
            p = probe(family, impl, "canonical", SEED, ds)
            for name, fn in check_fns(p).items():
                reps = max(2, args.repeats // 3) if name == "S-grad" else args.repeats
                sec = timeit(fn, reps)
                records.append({"family": family, "impl": impl, "check": name, "seconds": sec,
                                "train_step_seconds": step})
                rows.append([family, impl.upper(), name, f"{sec * 1000:.1f}", f"{sec / step:.1f}"])
            rows.append([family, impl.upper(), "one training step (batch 64, float32)", f"{step * 1000:.1f}", "1"])
    gpu = gpu_timings(args.e1)
    md = ["# C2: cost of each check", "",
          f"CPU ({torch.get_num_threads()} threads), median of {args.repeats} repeats after a warm-up (S-grad: fewer). "
          "Checks run on the E1 probe (batch 4, float64); a training step is one Adam step of the same model at batch "
          "64 in float32.", "",
          table(["Family", "Impl.", "Check", "ms", "Training steps"], rows)]
    if gpu:
        md += ["", "Median per-check time recorded in the E1 and sweep rows (CUDA, batch 4, float64, canonical "
               "variant, includes gradcheck setup):", "",
               table(["Family", "Impl.", "Check", "ms"],
                     [[f, i, c, f"{v * 1000:.1f}"] for (f, i, c), v in sorted(gpu.items())])]
    write(args.out, "c2_check_cost", {"records": records, "e1_gpu_median_seconds": {"|".join(k): v for k, v in gpu.items()},
                                      "seconds": time.perf_counter() - start}, "\n".join(md))


if __name__ == "__main__":
    main()
