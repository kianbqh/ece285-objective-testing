"""Rebuild the Min-SNR panel from the archived native-loss probes and sample scores."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[1] / "outputs" / "silent-ddpm-2026-12-11"
COLORS = {"Parent": "#9b4323", "Fixed": "#006b70"}
MARKERS = {"Parent": "o", "Fixed": "s"}


def read_json(filename):
    return json.loads((RECORDS / filename).read_text(encoding="utf-8"))


def weight_profile(alias):
    rows = read_json(f"objective_{alias}_l2.json")["rows"]
    selected = [r for r in rows if r["objective"] == "pred_noise"]
    on = defaultdict(list)
    for row in selected:
        if row["min_snr"]:
            on[row["t"]].append(row["observed_weight"])
        elif abs(row["observed_weight"] - 1) > 1e-5:
            raise ValueError("Unweighted epsilon probe no longer matches the unit control.")
    if len(on) != 6 or any(len(v) != 2 for v in on.values()):
        raise ValueError("Expected six timesteps with two paired fixtures per version.")
    times = sorted(on)
    return times, [mean(on[t]) for t in times]


def main():
    reveal = read_json("target-reveal.json")
    aliases = {sha: alias for alias, sha in reveal["labels"].items()}
    versions = {"Parent": aliases[reveal["parent"]], "Fixed": aliases[reveal["fixed"]]}
    pairs = read_json("05-all-metrics.json")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#737373", "axes.linewidth": 0.55,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.55, "ytick.major.width": 0.55,
    })
    fig, (weights, scores) = plt.subplots(1, 2, figsize=(6.1, 2.12))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.22, top=0.85, wspace=0.44)
    for ax, title in [(weights, "(a)  Weight of a fixed prediction error"),
                      (scores, "(b)  Generation after training")]:
        ax.set_title(title, loc="left", fontsize=8.7, fontweight="semibold", pad=6)
        ax.tick_params(pad=3)
        ax.grid(axis="y", color="#e5e5e5", lw=0.55)
        ax.set_axisbelow(True)

    for name, alias in versions.items():
        times, values = weight_profile(alias)
        weights.plot(times, values, color=COLORS[name], marker=MARKERS[name],
                     markersize=3.7, markeredgewidth=0.45, lw=1.3, label=name, zorder=3)
    weights.axhline(1, color="#555555", ls=(0, (2, 2)), lw=0.9,
                    label="Off (both)", zorder=2)
    weights.set_yscale("log")
    weights.set_ylim(0.0012, 780)
    weights.set_yticks([0.01, 1, 100], ["0.01", "1", "100"])
    weights.yaxis.set_minor_locator(NullLocator())
    weights.set_xticks(times)
    weights.set_ylabel("Noise-loss weight")
    weights.set_xlabel("Diffusion timestep (100-step probe)")
    weights.legend(loc="upper left", fontsize=7.3, frameon=False, handlelength=1.7,
                   borderpad=0, labelspacing=0.23, handletextpad=0.45, borderaxespad=0.34)

    scores.set_ylim(0, 1090)
    scores.set_yticks([0, 250, 500, 750, 1000])
    scores.set_xlim(-0.58, len(pairs) - 0.45)
    scores.set_ylabel("MNIST feature FD (lower is better)", fontsize=7.7)
    scores.set_xlabel("Paired training seed")
    scores.set_xticks(range(len(pairs)),
                      [f"{p['seed']} (held out)" if p["seed"] == 463 else str(p["seed"])
                       for p in pairs])
    for i, pair in enumerate(pairs):
        fd = {name: pair["distance_" + alias] for name, alias in versions.items()}
        scores.plot([i, i], [fd["Parent"], fd["Fixed"]], c="#a9adb0", lw=1.1, zorder=1)
        for name, value in fd.items():
            scores.scatter(i, value, c=COLORS[name], marker=MARKERS[name], s=17,
                           linewidths=0.4, zorder=3)
            scores.annotate(f"{value:.0f}", (i, value), (6, 0), textcoords="offset points",
                            ha="left", va="center", color=COLORS[name], fontsize=7)

    fig.savefig(HERE / "min-snr-diagnosis.pdf",
                metadata={"Title": "Min-SNR objective probes and paired MNIST generation",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
