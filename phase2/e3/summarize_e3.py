"""Summarize an E3 run: paired endpoint table, training curves, and image panels.

    python phase2/e3/summarize_e3.py phase2/results/e3/<run-id>

Writes e3_summary.json, e3_report.md, e3_curves.png/pdf, e3_prior_samples.png and e3_reconstructions.png
into the run folder. Every seed is shown; none is selected. With three paired seeds the summary is
descriptive: per-seed values, the paired difference, and its mean and range, with no significance test.
"""
from __future__ import annotations

import json
import pathlib
import sys

VERSIONS = ("canonical", "kl_omitted")
LABEL = {"canonical": "correct  R + 0.7K", "kl_omitted": "KL omitted  R"}
COLOR = {"canonical": "#2a78d6", "kl_omitted": "#eb6834"}
INK, GRID = "#52514e", "#e1e0d9"
# (key, table label, decimals)
METRICS = [
    ("R", "R (recon. NLL, nats)", 2),
    ("K", "K (KL to prior, nats)", 2),
    ("neg_elbo", "R + K (neg. ELBO)", 2),
    ("declared_objective", "R + 0.7K (declared)", 2),
    ("active_units", "Active units (of 8)", 0),
    ("code_mean_l2", "‖mean code‖₂", 3),
    ("aggregate_var_mean", "Aggregate var. (mean over dims)", 3),
    ("aggregate_var_max", "Aggregate var. (max over dims)", 3),
    ("posterior_std_mean", "Mean posterior std", 4),
    ("aggregate_gauss_kl_to_prior", "Gaussian KL(q(z) ‖ N(0,I))", 3),
]


def fmt(v, d):
    return f"{v:.{d}f}" if d else f"{v:.0f}"


def paired(by, seeds, split):
    rows = []
    for key, label, d in METRICS:
        c = [by[("canonical", s)][split][key] for s in seeds]
        k = [by[("kl_omitted", s)][split][key] for s in seeds]
        diff = [b - a for a, b in zip(c, k)]
        rows.append({"metric": key, "label": label, "decimals": d, "correct": c, "kl_omitted": k,
                     "diff_kl_omitted_minus_correct": diff, "diff_mean": sum(diff) / len(diff),
                     "diff_min": min(diff), "diff_max": max(diff),
                     "same_sign_all_seeds": all(x > 0 for x in diff) or all(x < 0 for x in diff)})
    return rows


def markdown(rows, seeds, split_note):
    head = ("| Metric | " + " | ".join(f"correct s{s}" for s in seeds) + " | "
            + " | ".join(f"KL-omitted s{s}" for s in seeds) + " | Δ mean [min, max] | Same sign |")
    lines = [head, "|" + "---|" * (2 + 2 * len(seeds) + 1)]
    for r in rows:
        d = r["decimals"]
        cells = [fmt(v, d) for v in r["correct"]] + [fmt(v, d) for v in r["kl_omitted"]]
        dd = max(d, 2)
        lines.append(f"| {r['label']} | " + " | ".join(cells)
                     + f" | {r['diff_mean']:+.{dd}f} [{r['diff_min']:+.{dd}f}, {r['diff_max']:+.{dd}f}]"
                     + f" | {'yes' if r['same_sign_all_seeds'] else 'no'} |")
    return f"{split_note}\n\nΔ = KL-omitted minus correct, per paired seed.\n\n" + "\n".join(lines)


def plot_curves(run, by, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.edgecolor": "#c3c2b7", "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK, "axes.titlesize": 7.5, "axes.titleweight": "bold",
                         "pdf.fonttype": 42})
    panels = [("R", "(a) reconstruction NLL R"), ("K", "(b) KL to prior K"),
              ("declared_objective", "(c) declared R + 0.7K"),
              ("aggregate_gauss_kl_to_prior", "(d) KL(q(z) ‖ N(0,I)), Gaussian fit")]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.2, 2.0), gridspec_kw={"wspace": 0.45})
    for ax, (m, title) in zip(axes, panels):
        for v in VERSIONS:
            for i, s in enumerate(seeds):
                h = by[(v, s)]["history"]
                ax.plot([p["step"] for p in h], [p[m] for p in h], color=COLOR[v], lw=1.2, alpha=0.85, marker="o", ms=1.8,
                        label=LABEL[v] if i == 0 else None)
        ax.set_title(title, loc="left")
        ax.set_xlabel("step (512 validation images)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].set_yscale("log")
    axes[3].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=6)
    fig.savefig(run / "e3_curves.pdf", bbox_inches="tight")
    fig.savefig(run / "e3_curves.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def panel(run, seeds, prefix, out_name):
    """Rows: versions; columns: seeds. Every seed is shown."""
    from PIL import Image

    tiles = [Image.open(run / "images" / f"{prefix}_{v}_seed{s}.png") for v in VERSIONS for s in seeds]
    w, h = tiles[0].size
    gap = 8
    img = Image.new("RGB", (len(seeds) * (w + gap) - gap, len(VERSIONS) * (h + gap) - gap), "white")
    for i, t in enumerate(tiles):
        img.paste(t, ((i % len(seeds)) * (w + gap), (i // len(seeds)) * (h + gap)))
    img.save(run / out_name)


def main(run):
    run = pathlib.Path(run)
    runs = json.loads((run / "e3_runs.json").read_text())
    by = {(r["version"], r["seed"]): r for r in runs}
    seeds = sorted(s for s in {r["seed"] for r in runs} if all((v, s) in by for v in VERSIONS))
    if not seeds:
        raise SystemExit("no seed has both versions; nothing to pair")
    completed = run / "COMPLETED.json"
    pairing = json.loads(completed.read_text()).get("same_initial_parameters_per_seed") if completed.exists() else None

    test_rows = paired(by, seeds, "final_test")
    val_rows = paired(by, seeds, "final_val")
    summary = {
        "seeds": seeds, "same_initial_parameters_per_seed": pairing,
        "diverged": [(r["version"], r["seed"], r["diverged_at_step"]) for r in runs if r["diverged_at_step"]],
        "train_seconds": {f"{r['version']}_seed{r['seed']}": r["train_seconds"] for r in runs},
        "test": test_rows, "validation": val_rows,
        "note": "Paired seeds, descriptive only; no significance test. Training losses are not compared.",
    }
    (run / "e3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_curves(run, by, seeds)
    panel(run, seeds, "prior", "e3_prior_samples.png")
    panel(run, seeds, "recon", "e3_reconstructions.png")

    report = [
        f"# E3 report: {run.name}", "",
        f"Seeds {seeds}; same initial parameters per seed: {pairing}; diverged runs: {summary['diverged'] or 'none'}.",
        "",
        "## Test set (10,000 images, evaluated once after training)", "",
        markdown(test_rows, seeds, "Final step, three fixed posterior draws for R, analytic K."), "",
        "## Validation set (5,000 images)", "",
        markdown(val_rows, seeds, "Same evaluator on the held-out validation split."), "",
        "## Figures", "",
        "- `e3_curves.png`: R, K, R + 0.7K and the aggregate-posterior KL on 512 validation images every 500 steps.",
        "- `e3_prior_samples.png`: 64 fixed z ~ N(0, I) per model; rows correct / KL omitted, columns seeds.",
        "- `e3_reconstructions.png`: 32 fixed test images (top half) and their reconstructions at z = μ.",
    ]
    (run / "e3_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main(sys.argv[1])
