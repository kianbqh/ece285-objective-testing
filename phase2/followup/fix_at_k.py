"""A5b: cost of catching the KL-omitted error late. Train with the KL omitted for k steps, fix the loss, continue.

    python phase2/followup/fix_at_k.py --out phase2/results/followup/<run-id>

Same model, data split, seeds, optimizer and minibatch/noise streams as E3. The run trains on R (kl_omitted)
for k steps, then on the declared R + 0.7K for 5,000 more steps with the same Adam state, as a user who fixes
the code and resumes from the checkpoint would. k = 0 is the correct E3 run, so it is the reference; catching
the error before the first step, as the E1 checks do, corresponds to k = 0.

Reported per k: the final test metrics after the 5,000 corrected steps, the gap to k = 0, and how many corrected
steps it takes for the declared objective on the 5,000 validation images to come within 1% of the k = 0 run's
final value. Extra steps = (k + recovery steps) - (recovery steps of k = 0): the training a late fix costs.
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import torch

from common import PILOT, table, vae, write
import run_e3  # noqa: E402

SETTINGS = {"ks": [0, 500, 1000, 2500, 5000], "steps_after": 5000, "eval_every": 250, "within": 0.01}
METRICS = ("R", "K", "declared_objective", "aggregate_gauss_kl_to_prior", "active_units")


def train(seed, k, x_train, val_trend, steps_after, eval_every):
    device = torch.device("cpu")
    model = run_e3.build(seed, "kl_omitted", device)  # same initial parameters for every version
    opt = torch.optim.Adam(model.parameters(), lr=run_e3.CONFIG["lr"])
    order_gen, noise_gen = run_e3.streams(seed)
    n, bs = len(x_train), run_e3.CONFIG["batch_size"]
    history = []
    for step in range(1, k + steps_after + 1):
        case = "kl_omitted" if step <= k else "canonical"
        idx = torch.randint(n, (bs,), generator=order_gen)
        noise = torch.randn(bs, vae.LATENT_DIM, generator=noise_gen)
        opt.zero_grad(set_to_none=True)
        vae.candidate_loss(model, x_train[idx], noise, case, beta=run_e3.CONFIG["beta"])["loss"].backward()
        opt.step()
        if step % eval_every == 0:
            m = run_e3.evaluate(model, val_trend, device)
            history.append({"step": step, "since_fix": step - k, **{key: m[key] for key in METRICS}})
    return model, history


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=run_e3.CONFIG["seeds"])
    ap.add_argument("--ks", type=int, nargs="+", default=SETTINGS["ks"])
    ap.add_argument("--steps-after", type=int, default=SETTINGS["steps_after"])
    ap.add_argument("--data-root", type=pathlib.Path, default=PILOT / "data")
    args = ap.parse_args(argv)
    ks = sorted(set(args.ks) | {0})
    start = time.perf_counter()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    x_all, x_test = run_e3.load_mnist(args.data_root)
    train_ids, val_ids = run_e3.split_ids(len(x_all))
    x_train, x_val = x_all[train_ids], x_all[val_ids]
    val_trend = x_val  # all 5,000 validation images: the recovery criterion needs low noise
    runs = []
    for seed in args.seeds:
        for k in ks:
            model, history = train(seed, k, x_train, val_trend, args.steps_after, SETTINGS["eval_every"])
            runs.append({"seed": seed, "k": k, "history": history,
                         "final_test": run_e3.evaluate(model, x_test, torch.device("cpu"))})
            print(f"A5b seed {seed} k {k}: test R+0.7K {runs[-1]['final_test']['declared_objective']:.2f} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)

    by = {(r["seed"], r["k"]): r for r in runs}
    rows, summary = [], []
    base = None
    for k in ks:
        gaps, recover = {m: [] for m in METRICS}, []
        for seed in args.seeds:
            r, ref = by[(seed, k)], by[(seed, 0)]
            for m in METRICS:
                gaps[m].append(r["final_test"][m] - ref["final_test"][m])
            target = ref["history"][-1]["declared_objective"] * (1 + SETTINGS["within"])
            hit = next((h["since_fix"] for h in r["history"] if h["since_fix"] > 0
                        and h["declared_objective"] <= target), None)
            recover.append(hit)
        summary.append({"k": k, "gap_vs_k0": gaps, "corrected_steps_to_within_1pct": recover})
        rec = [x for x in recover if x is not None]
        if k == 0:
            base = float(np.mean(rec)) if len(rec) == len(recover) else float("nan")
        rows.append([k, f"{np.mean(gaps['declared_objective']):+.2f}", f"{np.mean(gaps['R']):+.2f}",
                     f"{np.mean(gaps['K']):+.2f}", f"{np.mean(gaps['aggregate_gauss_kl_to_prior']):+.3f}",
                     ", ".join("never" if x is None else str(x) for x in recover),
                     "-" if len(rec) < len(recover) else f"{k + np.mean(rec) - base:.0f}"])
    plot(args.out, runs, ks)
    md = ["# A5b: catching the KL-omitted error at step k", "",
          f"Seeds {args.seeds}. Each run trains on R for k steps, then on R + 0.7K for {args.steps_after} steps with "
          f"the same Adam state. Gaps are the test metric minus the k = 0 (correct) run of the same seed, averaged "
          f"over seeds. Recovery is the number of corrected steps until the declared objective on the 5,000 "
          f"validation images is within {SETTINGS['within']:.0%} of the k = 0 run's final value (evaluated every "
          f"{SETTINGS['eval_every']} steps). Extra steps = k + mean recovery − mean recovery at k = 0: the training "
          f"a late fix costs compared with catching the error before the first step.", "",
          table(["k (steps before the fix)", "Δ R + 0.7K", "Δ R", "Δ K", "Δ KL(q(z) ‖ prior)",
                 "Recovery (corrected steps, per seed)", "Extra steps"], rows), "",
          "- `a5b_fix_at_k.png`: declared objective and aggregate-posterior KL against steps since the fix."]
    write(args.out, "a5b_fix_at_k", {"settings": {**SETTINGS, "ks": ks, "steps_after": args.steps_after},
                                     "summary": summary, "runs": runs, "seconds": time.perf_counter() - start},
          "\n".join(md))


def plot(out, runs, ks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold", "pdf.fonttype": 42})
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(ks)))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), gridspec_kw={"wspace": 0.35})
    for ax, (m, title) in zip(axes, [("declared_objective", "(a) declared R + 0.7K"),
                                     ("aggregate_gauss_kl_to_prior", "(b) KL(q(z) ‖ N(0,I)), Gaussian fit")]):
        for c, k in zip(colors, ks):
            for i, r in enumerate(x for x in runs if x["k"] == k):
                h = r["history"]
                ax.plot([p["step"] for p in h], [p[m] for p in h], color=c, lw=1.0, alpha=0.8,
                        label=f"fixed at k = {k}" if i == 0 else None)
            if k:
                ax.axvline(k, color=c, lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel("training step (dotted: when the loss was fixed)")
        ax.set_title(title, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=5.5)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "a5b_fix_at_k.png", bbox_inches="tight", dpi=200)
    fig.savefig(out / "a5b_fix_at_k.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
