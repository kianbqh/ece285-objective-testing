"""Summarize an E3-D run (DDPM behavior study): endpoint table, symptom matrix, curves, sample panel.

    python phase2/e3/summarize_e3d.py phase2/results/e3d/<run-id>

Writes e3d_summary.json, e3d_report.md, e3d_curves.png/pdf and e3d_samples.png into the run folder.

The symptom matrix asks the same questions as E3 for the VAE:
- reference-free monitors on the run's own training loss (non-finite, upward trend, spike, and no progress);
- the first step from which the declared objective (plain eps-MSE on the same minibatch) stays further from the
  correct run of the same seed than 2x the spread between correct runs (needs a correct implementation);
- the end state: validation eps-MSE of the EMA model and FID of 10,000 DDIM samples.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize_e3  # noqa: E402

CORRECT = "canonical"
ORDER = ["canonical", "target_x0", "reduction_sum", "target_bias", "detach_pred",
         "sgd/canonical", "sgd/reduction_sum", "bias_0.01", "bias_0.03"]
LABEL = {"canonical": "correct (Adam)", "target_x0": "target_x0", "reduction_sum": "reduction_sum",
         "target_bias": "target_bias (+0.1)", "detach_pred": "detach_pred", "sgd/canonical": "correct (SGD)",
         "sgd/reduction_sum": "reduction_sum (SGD)", "bias_0.01": "target bias +0.01", "bias_0.03": "target bias +0.03"}


def tag(version, seed):
    return f"{version.replace('/', '-')}_seed{seed}"


def num(v, d=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{v:.{d}f}" if abs(v) < 1e5 else f"{v:.1e}"


def span(vals, d=2):
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if not vals:
        return "n/a"
    lo, hi = num(min(vals), d), num(max(vals), d)
    return lo if lo == hi else f"{lo} to {hi}"


def steps(vals):
    return "never" if all(v is None for v in vals) else ", ".join("never" if v is None else str(v) for v in vals)


def main(run):
    run = pathlib.Path(run)
    runs = [json.loads(l) for l in (run / "runs.jsonl").read_text().splitlines() if l.strip()]
    by = {(r["version"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs})
    versions = [v for v in ORDER if any(r["version"] == v for r in runs)]
    traces = {}
    for (v, s) in by:
        f = run / "traces" / f"{tag(v, s)}.npz"
        if f.exists():
            with np.load(f) as z:
                traces[(v, s)] = {k: z[k] for k in z.files}

    # Spread between correct (Adam) runs of different seeds, for the reference-based separation.
    spread = None
    if sum((CORRECT, s) in traces for s in seeds) >= 2:
        sm = [summarize_e3.trailing_mean(traces[(CORRECT, s)]["declared_loss"], 100) for s in seeds
              if (CORRECT, s) in traces]
        n = min(len(x) for x in sm)
        spread = np.max([np.abs(a[:n] - b[:n]) for i, a in enumerate(sm) for b in sm[i + 1:]], axis=0)

    rows_end, rows_sym, summary = [], [], []
    for v in versions:
        rr = [by[(v, s)] for s in seeds if (v, s) in by]
        val = [r["history"][-1]["val_declared_ema"] if r["history"] else None for r in rr]
        fails = [f"step {r['failure']['step']}: {r['failure']['error'][:40]}" for r in rr if r.get("failure")]
        rows_end.append([LABEL.get(v, v), len(rr), span([r.get("fid") for r in rr]), span(val, 4),
                         span([r.get("sample_mean") for r in rr], 3), "; ".join(fails) or "none",
                         span([r["train_seconds"] / 60 for r in rr], 1)])
        mon = [r.get("monitors") or {} for r in rr]
        sep = []
        for r in rr:
            key = (v, r["seed"])
            if v == CORRECT or spread is None or key not in traces or (CORRECT, r["seed"]) not in traces:
                sep.append(None)
            else:
                sep.append(summarize_e3.separation(traces[key]["declared_loss"],
                                                   traces[(CORRECT, r["seed"])]["declared_loss"], spread))
        rows_sym.append([LABEL.get(v, v)] + [steps([m.get(k) for m in mon])
                                             for k in ("nonfinite", "upward_trend", "spike", "no_progress")]
                        + (["reference"] if v == CORRECT else [steps(sep)]))
        summary.append({"version": v, "seeds": [r["seed"] for r in rr], "fid": [r.get("fid") for r in rr],
                        "val_declared_ema": val, "sample_mean": [r.get("sample_mean") for r in rr],
                        "failures": [r.get("failure") for r in rr], "monitors": mon, "declared_separation": sep,
                        "train_seconds": [r["train_seconds"] for r in rr]})

    plot(run, by, traces, versions, seeds)
    panel(run, versions, seeds)
    md = [f"# E3-D report: {run.name}", "",
          f"Small U-Net DDPM on MNIST, seeds {seeds}. FID: small-classifier features (as in A6), 10,000 DDIM samples "
          "(100 steps) from the EMA model against the 10,000 test images. Validation eps-MSE: declared objective on "
          "1,000 held-out images at fixed noise and timesteps, EMA model, last evaluation. Sample mean: average pixel "
          "value in [0, 1] (MNIST test mean is about 0.13).", "",
          "## End state", "",
          "| Version | Runs | FID | Validation eps-MSE | Sample mean | Stopped early | Train minutes |",
          "|---|---|---|---|---|---|---|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows_end] + [
          "", "## Symptom matrix: what monitoring would have shown", "",
          "First step at which each signal fires, per seed. Monitors on the own training loss: non-finite, upward "
          "trend (100-step mean 2% above its value 500 steps earlier), spike (6 standard deviations above the "
          "previous 200 steps), no progress (100-step mean at step 2,000 above 95% of the first 100 steps). "
          "Declared objective separates: the plain eps-MSE on the same minibatch stays further from the correct run "
          "than 2x the spread between correct runs, for 200 steps (needs a correct implementation).", "",
          "| Version | Non-finite | Upward trend | Spike | No progress | Declared objective separates |",
          "|---|---|---|---|---|---|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows_sym] + [
          "", "## Figures", "",
          "- `e3d_curves.png`: own training loss and the declared eps-MSE (100-step means) for every run.",
          "- `e3d_samples.png`: 64 DDIM samples per run; one row per version, one column per seed."]
    (run / "e3d_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (run / "e3d_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def plot(run, by, traces, versions, seeds):
    plt = summarize_e3.style()
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    # Runs stopped by a non-finite loss within the first 100 steps would set the y-range by themselves (about
    # 1e17), so they are left out and named in a note under the plot.
    stopped = sorted({v for (v, s), r in by.items() if r.get("failure") and r.get("steps_completed", 0) < 100},
                     key=versions.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.4), gridspec_kw={"wspace": 0.35})
    for ax, (key, title) in zip(axes, [("own_loss", "(a) own training loss"),
                                       ("declared_loss", "(b) declared eps-MSE on the same minibatch")]):
        for c, v in zip(colors, versions):
            if v in stopped:
                continue
            for i, s in enumerate(seeds):
                tr = traces.get((v, s))
                if tr is None or not len(tr[key]):
                    continue
                y = summarize_e3.trailing_mean(np.nan_to_num(tr[key], nan=np.inf), 100)
                ax.plot(np.arange(1, len(y) + 1), y, color=c, lw=0.9, alpha=0.8, label=LABEL.get(v, v) if i == 0 else None)
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_title(title, loc="left")
        summarize_e3.clean(ax)
    axes[1].legend(frameon=False, fontsize=5.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    if stopped:
        steps_ = sorted({by[(v, s)]["failure"]["step"] for v in stopped for s in seeds if (v, s) in by})
        fig.text(0.1, -0.08, "Not shown: " + ", ".join(LABEL.get(v, v) for v in stopped)
                 + f" (non-finite loss at step {', '.join(map(str, steps_))} on every seed).", fontsize=6)
    fig.savefig(run / "e3d_curves.png", bbox_inches="tight", dpi=200)
    fig.savefig(run / "e3d_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def panel(run, versions, seeds):
    from PIL import Image
    tiles = {(v, s): run / "images" / f"{tag(v, s)}.png" for v in versions for s in seeds}
    have = {k: Image.open(p) for k, p in tiles.items() if p.exists()}
    if not have:
        return
    w, h = next(iter(have.values())).size
    gap = 8
    img = Image.new("RGB", (len(seeds) * (w + gap) - gap, len(versions) * (h + gap) - gap), "white")
    for (v, s), t in have.items():
        img.paste(t, (seeds.index(s) * (w + gap), versions.index(v) * (h + gap)))
    img.save(run / "e3d_samples.png")


if __name__ == "__main__":
    main(sys.argv[1])
