"""Build the local coverage and behavior figures from tracked experimental records."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "phase2" / "results"
OUT = HERE / "figures"
INK, ACCENT, MUTED = "#173239", "#08746E", "#4F666C"
LIGHT, GOLD = "#EAF0F0", "#F1C481"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlecolor": INK, "axes.edgecolor": "#CAD5D5"})
SEEDS = [17, 29, 43]


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=185, bbox_inches="tight", pad_inches=0.09, facecolor="white")
    plt.close(fig)


def coverage():
    with (RESULTS / "e1/e1_cuda_01/e1.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 96 and all(r["status"] == "complete" for r in rows)
    cases = ["beta_all", "kl_omitted", "kl_sign", "detach_recon",
             "target_x0", "reduction_sum", "target_bias", "detach_pred"]
    labels = ["β multiplies the whole loss", "KL omitted", "KL sign flipped", "Reconstruction detached",
              "Clean input used as target", "Pixels summed", "Constant target offset", "Prediction detached"]
    methods = ["s_finite", "s_gradcheck", "c0", "c1", "m_reference"]
    method_labels = ["Finite check", "Gradcheck", "Relations C0", "Relations C1", "Reference M"]
    codes = {"pass": 0, "fail": 1, "pass_with_gaps": 2}
    values = np.empty((8, 5), dtype=int)
    for i, case in enumerate(cases):
        subset = [r for r in rows if r["case"] == case and r["label"] == "incorrect"]
        assert len(subset) == 6 and len({(r["seed"], r["implementation"]) for r in subset}) == 6
        for j, method in enumerate(methods):
            verdicts = {r[method] for r in subset}
            assert len(verdicts) == 1
            values[i, j] = codes[verdicts.pop()]
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    fig.subplots_adjust(left=.30, right=.99, bottom=.09, top=.87)
    ax.imshow(values, cmap=ListedColormap([LIGHT, ACCENT, GOLD]), vmin=0, vmax=2, aspect="auto")
    for i, row in enumerate(values):
        for j, val in enumerate(row):
            ax.text(j, i, ["·", "flag", "gap"][val], ha="center", va="center",
                    color="white" if val == 1 else INK, fontsize=10, weight="bold" if val else "regular")
    ax.set_xticks(range(5), method_labels, fontsize=10, weight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(8), labels, fontsize=11)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 8, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    ax.axhline(3.5, lw=2.8, color="white")
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, family in [(1.5, "VAE"), (5.5, "DDPM")]:
        ax.text(-.42, i, family, transform=ax.get_yaxis_transform(), rotation=90,
                va="center", ha="center", color=ACCENT, weight="bold", fontsize=10)
    save(fig, "coverage.png")


def first_digits(path, row_index, columns):
    # torchvision.save_image uses a 2-pixel outer margin and a 30-pixel stride
    # for the tracked 28x28 images. Keep an identical set of leftmost positions.
    with Image.open(path) as im:
        a = np.asarray(im.convert("L"))
    first = 2 + row_index * 30
    assert a.shape[0] >= first + 28 and a.shape[1] >= 2 + (columns - 1) * 30 + 28
    return a[first:first + 28, 2:2 + (columns - 1) * 30 + 28]


def draw_strip(ax, digits):
    ax.imshow(digits, cmap="gray", interpolation="nearest", vmin=0, vmax=255, aspect="equal")
    ax.axis("off")


def ddpm():
    folder = RESULTS / "e3d/e3d_01"
    rows = [json.loads(line) for line in (folder / "runs.jsonl").read_text().splitlines()]
    data = {(r["version"], r["seed"]): r for r in rows}
    versions = ["canonical", "bias_0.01", "bias_0.03"]
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3), gridspec_kw={"wspace": .32})
    for ax, metric in zip(axes, ["mse", "fid"]):
        for seed, color, mark in zip(SEEDS, [ACCENT, "#9C5322", "#527B99"], ["o", "s", "^"]):
            rr = [data[v, seed] for v in versions]
            vals = [r["history"][-1]["val_declared_ema"] if metric == "mse" else r["fid"] for r in rr]
            ax.plot([0, .01, .03], vals, color=color, marker=mark, linewidth=1.7,
                    markersize=5, label=f"Seed {seed}")
        ax.set_xticks([0, .01, .03], ["0", "+0.01", "+0.03"])
        ax.set_xlabel("Bias added to the training target", fontsize=10)
        ax.set_title("Held-out noise-prediction MSE" if metric == "mse" else "MNIST-feature Fréchet distance",
                     loc="left", fontsize=13, weight="bold", pad=9)
        ax.grid(axis="y", alpha=.5, color="#CCD8D8")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=10)
        if metric == "mse":
            ax.set_ylim(.0208, .0221)
            ax.set_yticks([.0208, .0212, .0216, .0220])
        else:
            ax.set_ylim(0, 245)
            ax.set_yticks([0, 50, 100, 150, 200])
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "ddpm-bias.png")
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 1.65))
    for ax, v, label in zip(axes, versions, ["Correct", "Bias +0.01", "Bias +0.03"]):
        draw_strip(ax, first_digits(folder / "images" / f"{v}_seed17.png", 0, 8))
        ax.text(-.04, .5, label, transform=ax.transAxes, ha="right", va="center",
                fontsize=12, weight="bold")
    fig.subplots_adjust(top=.99, bottom=.01, hspace=.12, left=.20, right=.98)
    save(fig, "ddpm-samples.png")


def vae():
    folder = RESULTS / "e3/e3_cpu_01/images"
    fig, axes = plt.subplots(3, 2, figsize=(9.4, 2.65))
    fig.subplots_adjust(left=.17, right=.985, hspace=.20, wspace=.12, top=.83, bottom=.01)
    for j, (version, label) in enumerate([("canonical", "Correct β-VAE"), ("kl_omitted", "Training without KL")]):
        recon = folder / f"recon_{version}_seed17.png"
        prior = folder / f"prior_{version}_seed17.png"
        strips = [first_digits(recon, 0, 8), first_digits(recon, 2, 8), first_digits(prior, 0, 8)]
        for i, digits in enumerate(strips):
            draw_strip(axes[i, j], digits)
            if j == 0:
                axes[i, j].text(-.05, .5, ["Test inputs", "Reconstructions", "Prior samples"][i],
                                transform=axes[i, j].transAxes, va="center", ha="right",
                                fontsize=11, weight="bold")
        axes[0, j].text(.5, 1.30, label, transform=axes[0,j].transAxes, ha="center",
                        va="bottom", fontsize=13, weight="bold")
    save(fig, "vae-samples.png")


def recovery():
    folder = RESULTS / "extensions/sampling"
    arms = ["clean", "clean_plus", "biased", "post_brightness", "diagnosed_minus"]
    labels = ["Clean", "Clean\n+ offset", "Biased", "Match\nbrightness", "Subtract\nestimate"]
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 2.9))
    fig.subplots_adjust(left=.065, right=.99, bottom=.24, top=.79, wspace=.24)
    for ax, dose in zip(axes, ("0.01", "0.03")):
        for i, (seed, color, marker) in enumerate(zip(SEEDS, [ACCENT, "#9C5322", "#527B99"], ["o","s","^"])):
            values = []
            for arm in arms:
                name = f"s{seed}_clean" if arm == "clean" else f"s{seed}_{dose}_{arm}"
                row = json.loads((folder / "rows" / (name + ".json")).read_text())
                assert row["arm"] == arm and row["seed"] == seed and row["samples"] == 10000
                values.append(row["feature_fd"])
            position = np.arange(len(arms)) + (i - 1) * .045
            ax.plot(position, values, marker=marker, color=color, lw=1.3, ms=4.5, label=str(seed))
        ax.set_title(f"Training offset +{dose}", loc="left", weight="bold", fontsize=13)
        ax.set_xticks(range(len(arms)), labels, fontsize=9)
        ax.set_xlim(-.25, len(arms)-.75)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.5, color="#CCD8D8")
        ax.tick_params(axis="y", labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MNIST feature FD ↓", fontsize=10)
    axes[1].legend(ncols=3, title="Training seed", frameon=False, loc="upper right",
                   bbox_to_anchor=(1.01, 1.43), fontsize=9, title_fontsize=9, columnspacing=.9)
    save(fig, "offset-recovery.png")


if __name__ == "__main__":
    coverage()
    ddpm()
    vae()
    recovery()
