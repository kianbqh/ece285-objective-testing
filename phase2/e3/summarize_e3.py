"""Summarize an E3 run: endpoint table, symptom matrix, curves, and image panels.

    python phase2/e3/summarize_e3.py phase2/results/e3/<run-id>

Writes e3_summary.json, e3_report.md, e3_curves.png/pdf, e3_rate_distortion.png/pdf (when the run has
beta-sweep arms), e3_prior_samples.png and e3_reconstructions.png into the run folder. Every seed is shown;
none is selected. With three paired seeds the summary is descriptive: per-seed values, the paired difference,
and its range, with no significance test.

Symptom matrix. For every incorrect version it asks what ordinary monitoring would have shown:

- Reference-free monitors read only that run's own training loss, as a user without a correct version
  would: a non-finite loss, an upward trend, and a spike. Their false alarms are counted on the correct runs.
- Reference-based separation compares the minibatch R and K of the incorrect run with the correct run of the
  same seed, and reports the first step at which the gap stays above the seed-to-seed spread of the correct
  runs. It needs a correct implementation to compare with, so it is an upper bound on what monitoring can see.
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys

import numpy as np

CORRECT = "canonical"
BUGS = ("beta_all", "kl_omitted", "kl_sign", "detach_recon")
SWEEP_PREFIX = "sweep_b"
LABEL = {"canonical": "correct  R + 0.7K", "beta_all": "beta_all  0.7(R + K)", "kl_omitted": "kl_omitted  R",
         "kl_sign": "kl_sign  R − 0.7K", "detach_recon": "detach_recon  sg(R) + 0.7K"}
COLOR = {"canonical": "#2a78d6", "beta_all": "#2e9e6b", "kl_omitted": "#eb6834", "kl_sign": "#8a5cd0",
         "detach_recon": "#b8860b"}
INK, GRID, SWEEP_COLOR = "#52514e", "#e1e0d9", "#898781"
# (key, table label)
METRICS = [
    ("R", "R"), ("K", "K"), ("declared_objective", "R + 0.7K"), ("active_units", "Active units"),
    ("code_mean_l2", "‖mean code‖"), ("aggregate_var_mean", "Aggregate var."),
    ("posterior_std_mean", "Posterior std"), ("aggregate_gauss_kl_to_prior", "Moment-matched Gaussian KL proxy"),
]
MONITOR = {"smooth": 100, "trend_lag": 500, "trend_rel": 0.02, "spike_window": 200, "spike_sigmas": 6.0,
           "separation_factor": 2.0, "separation_hold": 200}


def num(v) -> str:
    """Compact number for tables; training with kl_sign reaches astronomically large values."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "non-finite"
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 1e5 or a < 1e-3:
        return f"{v:.1e}"
    return f"{v:.0f}" if float(v).is_integer() and a >= 10 else f"{v:.3g}" if a < 10 else f"{v:.1f}"


def span(values) -> str:
    lo, hi = min(values), max(values)
    return num(lo) if num(lo) == num(hi) else f"{num(lo)} to {num(hi)}"


# ---------------------------------------------------------------------------------------------------------
# Monitors


def trailing_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Mean of the last w values (fewer at the start)."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - w, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def first_true(cond: np.ndarray):
    hits = np.flatnonzero(cond)
    return int(hits[0]) + 1 if len(hits) else None  # 1-based step


def reference_free(loss: np.ndarray) -> dict:
    """First step at which each own-loss monitor fires, or None."""
    m = MONITOR
    finite = np.isfinite(loss)
    out = {"nonfinite": first_true(~finite)}
    x = loss[: first_true(~finite) - 1] if out["nonfinite"] else loss
    with np.errstate(all="ignore"):
        sm = trailing_mean(x, m["smooth"])
        lag = m["trend_lag"]
        trend = np.zeros(len(x), dtype=bool)
        if len(x) > lag + m["smooth"]:
            prev = sm[:-lag]
            trend[lag:] = sm[lag:] > prev + m["trend_rel"] * np.abs(prev)
            trend[: lag + m["smooth"]] = False
        out["upward_trend"] = first_true(trend)
        w = m["spike_window"]
        spike = np.zeros(len(x), dtype=bool)
        if len(x) > w + 1:
            mean = trailing_mean(x, w)
            sq = trailing_mean(x * x, w)
            std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
            spike[w:] = x[w:] > mean[w - 1:-1] + m["spike_sigmas"] * std[w - 1:-1]
        out["spike"] = first_true(spike)
    fired = [v for v in out.values() if v]
    out["first_alarm"] = min(fired) if fired else None
    return out


def separation(bug: np.ndarray, correct: np.ndarray, spread: np.ndarray):
    """Retrospective first step of a sustained window; confirmation comes at onset + hold - 1."""
    m = MONITOR
    n = min(len(bug), len(correct), len(spread))
    if n < m["separation_hold"]:
        return None
    with np.errstate(all="ignore"):
        gap = np.abs(trailing_mean(bug[:n], m["smooth"]) - trailing_mean(correct[:n], m["smooth"]))
        above = ~(gap <= m["separation_factor"] * spread[:n])  # non-finite gaps count as separated
    hold = min(m["separation_hold"], n)
    run = np.convolve(above.astype(int), np.ones(hold, dtype=int), mode="valid") == hold
    return first_true(run)


def correct_spread(traces, seeds, key, reference=CORRECT) -> np.ndarray | None:
    """Largest gap between the smoothed signals of any two correct runs, per step."""
    sm = [trailing_mean(traces[(reference, s)][key], MONITOR["smooth"]) for s in seeds if (reference, s) in traces]
    if len(sm) < 2:
        return None
    n = min(len(x) for x in sm)
    return np.max([np.abs(a[:n] - b[:n]) for a, b in itertools.combinations(sm, 2)], axis=0)


# ---------------------------------------------------------------------------------------------------------
# Tables


def endpoint_rows(by, versions, seeds, split):
    rows = []
    for v in versions:
        have = [s for s in seeds if (v, s) in by]
        row = {"version": v, "seeds": have,
               "diverged_at_step": [by[(v, s)]["diverged_at_step"] for s in have]}
        for key, _ in METRICS:
            row[key] = [by[(v, s)][split][key] for s in have]
        rows.append(row)
    return rows


def endpoint_markdown(rows) -> str:
    lines = ["| Version | " + " | ".join(label for _, label in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for r in rows:
        name = LABEL.get(r["version"], r["version"])
        lines.append(f"| {name} | " + " | ".join(span(r[key]) for key, _ in METRICS) + " |")
    return "\n".join(lines)


def symptom_rows(by, traces, seeds):
    spreads = {k: correct_spread(traces, seeds, k) for k in ("R", "K")}
    rows = []
    for v in (CORRECT,) + BUGS:
        have = [s for s in seeds if (v, s) in traces]
        if not have:
            continue
        row = {"version": v, "seeds": have, "monitors": {}, "separation": {}}
        free = [reference_free(traces[(v, s)]["loss"]) for s in have]
        for name in ("nonfinite", "upward_trend", "spike", "first_alarm"):
            row["monitors"][name] = [f[name] for f in free]
        if v != CORRECT:
            for key in ("R", "K"):
                row["separation"][key] = [
                    separation(traces[(v, s)][key], traces[(CORRECT, s)][key], spreads[key])
                    if spreads[key] is not None and (CORRECT, s) in traces else None for s in have]
            ends = {}
            for key in ("R", "K", "declared_objective", "aggregate_gauss_kl_to_prior"):
                c = [by[(CORRECT, s)]["final_test"][key] for s in have if (CORRECT, s) in by]
                b = [by[(v, s)]["final_test"][key] for s in have if (CORRECT, s) in by]
                d = [y - x for x, y in zip(c, b)]
                ends[key] = {"diff": d, "same_sign_all_seeds": bool(d) and (all(x > 0 for x in d) or all(x < 0 for x in d))}
            row["endpoint_diff_vs_correct"] = ends
        rows.append(row)
    return rows


def steps(values) -> str:
    if all(v is None for v in values):
        return "never"
    return ", ".join("never" if v is None else str(v) for v in values)


def symptom_markdown(rows) -> str:
    head = ("| Version | Non-finite loss | Upward trend | Spike | R separation onset | K separation onset | "
            "Δ(R + 0.7K) at the end | Δ Gaussian KL proxy at the end |")
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["monitors"]
        cells = [steps(m["nonfinite"]), steps(m["upward_trend"]), steps(m["spike"])]
        if r["version"] == CORRECT:
            cells += ["reference", "reference", "reference", "reference"]
        else:
            e = r["endpoint_diff_vs_correct"]
            cells += [steps(r["separation"]["R"]), steps(r["separation"]["K"]),
                      span(e["declared_objective"]["diff"]), span(e["aggregate_gauss_kl_to_prior"]["diff"])]
        lines.append(f"| {LABEL[r['version']]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# Figures


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.edgecolor": "#c3c2b7", "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK, "axes.titlesize": 7.5, "axes.titleweight": "bold",
                         "pdf.fonttype": 42})
    return plt


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_curves(run, by, versions, seeds):
    plt = style()
    panels = [("R", "(a) reconstruction NLL R"), ("K", "(b) KL to prior K"),
              ("declared_objective", "(c) declared R + 0.7K"),
              ("aggregate_gauss_kl_to_prior", "(d) Gaussian KL proxy")]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.6, 2.1), gridspec_kw={"wspace": 0.45})
    for ax, (m, title) in zip(axes, panels):
        for v in versions:
            for i, s in enumerate(x for x in seeds if (v, x) in by):
                h = by[(v, s)]["history"]
                y = [p[m] if math.isfinite(p[m]) else float("nan") for p in h]
                ax.plot([p["step"] for p in h], y, color=COLOR[v], lw=1.1, alpha=0.85, marker="o", ms=1.6,
                        label=LABEL[v] if i == 0 else None)
        ax.set_title(title, loc="left")
        ax.set_xlabel("step (512 validation images)")
        ax.set_yscale("symlog", linthresh=1e-2) if m != "R" else ax.set_yscale("log")
        # kl_sign reaches values many orders of magnitude above the rest; keep the axis on the other versions.
        rest = [p[m] for v in versions if v != "kl_sign" for s in seeds if (v, s) in by
                for p in by[(v, s)]["history"] if math.isfinite(p[m])]
        if rest and "kl_sign" in versions:
            top = max(rest) * 3 if max(rest) > 0 else 1.0
            ax.set_ylim(top=top)
            ax.text(0.98, 0.97, "kl_sign above axis", transform=ax.transAxes, ha="right", va="top",
                    fontsize=5.5, color=COLOR["kl_sign"])
        clean(ax)
    axes[-1].legend(frameon=False, fontsize=5.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.savefig(run / "e3_curves.pdf", bbox_inches="tight")
    fig.savefig(run / "e3_curves.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_rate_distortion(run, by, versions, sweep, seeds):
    """Final test (K, R) of every model: the correct loss at several betas, and each error."""
    plt = style()
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    pts, off = [], []
    for v in sweep + [CORRECT]:
        beta = by[(v, seeds[0])]["train_beta"] if (v, seeds[0]) in by else None
        ks = [by[(v, s)]["final_test"]["K"] for s in seeds if (v, s) in by]
        rs = [by[(v, s)]["final_test"]["R"] for s in seeds if (v, s) in by]
        if ks:
            pts.append((beta, float(np.mean(ks)), float(np.mean(rs))))
            if v != CORRECT:
                ax.scatter(ks, rs, s=7, color=SWEEP_COLOR, zorder=2)
    pts.sort()
    ax.plot([p[1] for p in pts], [p[2] for p in pts], color=SWEEP_COLOR, lw=0.9, zorder=1,
            label="correct loss, β swept")
    for i, (beta, k, r) in enumerate(pts):
        ax.annotate(f"β={beta:g}", (k, r), textcoords="offset points", xytext=(0, 6 if i % 2 else -10),
                    ha="center", fontsize=5.5, color=INK)
    for v in versions:
        ks = [by[(v, s)]["final_test"]["K"] for s in seeds if (v, s) in by]
        rs = [by[(v, s)]["final_test"]["R"] for s in seeds if (v, s) in by]
        keep = [(k, r) for k, r in zip(ks, rs) if math.isfinite(k) and math.isfinite(r) and k < 1e4 and r < 1e4]
        if v in ("kl_sign", "detach_recon"):  # far from the curve; reported in a note, not on the axes
            if ks:
                off.append(f"{v}: K {span(ks)}, R {span(rs)}")
            continue
        if keep:
            ax.scatter(*zip(*keep), s=16, color=COLOR[v], zorder=3, label=LABEL[v],
                       marker="o" if v == CORRECT else "D")
    ax.set_xscale("log")
    if off:
        ax.text(0.98, 0.60, "off the axes:\n" + "\n".join(off), transform=ax.transAxes, ha="right", va="top",
                fontsize=5.5, color=INK)
    ax.set_xlabel("rate K (nats)")
    ax.set_ylabel("distortion R (nats)")
    ax.set_title("Test rate and distortion of every trained model", loc="left")
    clean(ax)
    ax.legend(frameon=False, fontsize=5.5)
    fig.savefig(run / "e3_rate_distortion.pdf", bbox_inches="tight")
    fig.savefig(run / "e3_rate_distortion.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def panel(run, versions, seeds, prefix, out_name):
    """Rows: versions; columns: seeds. Every seed is shown."""
    from PIL import Image

    tiles = {(v, s): Image.open(run / "images" / f"{prefix}_{v}_seed{s}.png") for v in versions for s in seeds
             if (run / "images" / f"{prefix}_{v}_seed{s}.png").exists()}
    w, h = next(iter(tiles.values())).size
    gap = 8
    img = Image.new("RGB", (len(seeds) * (w + gap) - gap, len(versions) * (h + gap) - gap), "white")
    for (v, s), t in tiles.items():
        img.paste(t, (seeds.index(s) * (w + gap), versions.index(v) * (h + gap)))
    img.save(run / out_name)


# ---------------------------------------------------------------------------------------------------------


def main(run):
    run = pathlib.Path(run)
    runs = json.loads((run / "e3_runs.json").read_text())
    by = {(r["version"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs})
    present = {r["version"] for r in runs}
    versions = [v for v in (CORRECT,) + BUGS if v in present]
    sweep = sorted((v for v in present if v.startswith(SWEEP_PREFIX)), key=lambda v: float(v[len(SWEEP_PREFIX):]))
    traces = {}
    for (v, s) in by:
        f = run / "traces" / f"{v}_seed{s}.npz"
        if f.exists():
            with np.load(f) as z:
                traces[(v, s)] = {k: z[k] for k in z.files}
    completed = run / "COMPLETED.json"
    pairing = json.loads(completed.read_text()).get("same_initial_parameters_per_seed") if completed.exists() else None

    test_rows = endpoint_rows(by, versions + sweep, seeds, "final_test")
    val_rows = endpoint_rows(by, versions + sweep, seeds, "final_val")
    symptoms = symptom_rows(by, traces, seeds)
    summary = {
        "seeds": seeds, "versions": versions, "sweep": sweep, "same_initial_parameters_per_seed": pairing,
        "diverged": [(r["version"], r["seed"], r["diverged_at_step"]) for r in runs if r["diverged_at_step"]],
        "train_seconds": {f"{r['version']}_seed{r['seed']}": r["train_seconds"] for r in runs},
        "monitor_settings": MONITOR, "test": test_rows, "validation": val_rows, "symptom_matrix": symptoms,
        "note": "Paired seeds, descriptive only; no significance test.",
    }
    (run / "e3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_curves(run, by, versions, seeds)
    if sweep:
        plot_rate_distortion(run, by, versions, sweep, seeds)
    panel(run, versions, seeds, "prior", "e3_prior_samples.png")
    panel(run, versions, seeds, "recon", "e3_reconstructions.png")

    m = MONITOR
    report = [
        f"# E3 report: {run.name}", "",
        f"Seeds {seeds}; same initial parameters per seed: {pairing}; runs stopped by a non-finite loss: "
        f"{summary['diverged'] or 'none'}.", "",
        "## Test set (10,000 images, evaluated once after training)", "",
        "Each cell gives the final-step range over seeds. R uses three fixed posterior draws. "
        "K is the mean analytic per-image KL. The aggregate-posterior proxy is the KL from "
        "a diagonal Gaussian matching the aggregate means and marginal variances to the standard normal.", "",
        endpoint_markdown(test_rows), "",
        "## Symptom matrix: what monitoring would have shown", "",
        "The first three columns give each seed's first alarm on its own training loss. "
        "The two separation columns give retrospective onset steps.", "",
        f"- **Non-finite loss, upward trend, spike** read only that run's own training loss. Trend: the "
        f"{m['smooth']}-step mean is more than {m['trend_rel']:.0%} above its value {m['trend_lag']} steps earlier. "
        f"Spike: a loss more than {m['spike_sigmas']:g} standard deviations above the previous "
        f"{m['spike_window']} steps. Alarms on the correct row are false alarms.",
        f"- **R and K separation onset** uses the correct run of the same seed. A window begins when the smoothed "
        f"gap stays above {m['separation_factor']:g}× the spread between correct runs for {m['separation_hold']} "
        f"consecutive steps. The earliest confirmation is the reported onset plus {m['separation_hold'] - 1} steps.",
        "- **Δ at the end** is the incorrect model minus the correct model of the same seed on the test set.", "",
        symptom_markdown(symptoms), "",
        "## Validation set (5,000 images)", "",
        endpoint_markdown(val_rows), "",
        "## Figures", "",
        "- `e3_curves.png` plots R, K, R + 0.7K and the moment-matched diagonal-Gaussian KL proxy on "
        "512 validation images every 500 steps.",
        "- `e3_prior_samples.png`: 64 fixed z ~ N(0, I) per model; one row per version, one column per seed.",
        "- `e3_reconstructions.png`: 32 fixed test images (top half) and their reconstructions at z = μ.",
    ]
    if sweep:
        report.append("- `e3_rate_distortion.png`: test R against K for the correct loss at each β and for each error.")
    (run / "e3_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main(sys.argv[1])
