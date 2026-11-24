"""Audit raw completed rows and draw the paired sampling results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "phase2/results/extensions/sampling"
ARMS = ("clean", "clean_plus", "biased", "post_brightness", "known_minus", "diagnosed_minus")
LABELS = ("Clean", "Clean\n+ offset", "Biased", "Match final\nbrightness", "Subtract\nknown", "Subtract\nestimate")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_out(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def span(vals, precision=2):
    return f"{min(vals):.{precision}f}–{max(vals):.{precision}f}"


def collect(base):
    manifest = load(base / "manifest.json")
    seeds, doses = manifest["seeds"], manifest["doses"]
    records = {}
    for path in sorted((base / "rows").glob("*.json")):
        row = load(path)
        key = (row["seed"], row["dose"], row["arm"])
        if key in records or row["signature"] != manifest["signature"] or row["samples"] != 10000:
            raise ValueError(f"Duplicate or inconsistent row {key}")
        if hashlib.sha256((base / "images" / (path.stem + ".png")).read_bytes()).hexdigest() != row["images_sha256"]:
            raise ValueError(f"Image digest mismatch in {key}")
        records[key] = row
    expected = {(s, None, "clean") for s in seeds}
    expected.update((s, d, a) for s in seeds for d in doses for a in ARMS[1:])
    if set(records) != expected:
        raise ValueError(f"Unfinished/unexpected rows. Missing {expected-set(records)}, extra {set(records)-expected}")
    rows, teacher = [], []
    for dose in doses:
        for seed in seeds:
            clean = records[seed, None, "clean"]
            biased = records[seed, dose, "biased"]
            denom = biased["feature_fd"] - clean["feature_fd"]
            for arm in ARMS:
                cur = clean if arm == "clean" else records[seed, dose, arm]
                if arm == "post_brightness" and abs(cur["pixel_mean"]-clean["pixel_mean"]) > 1e-6:
                    raise ValueError("Unmatched brightness")
                if arm == "diagnosed_minus" and not cur["estimate_sha256"]:
                    raise ValueError("Missing estimate provenance")
                gap = cur["feature_fd"] - clean["feature_fd"]
                recovery = (1.0 - gap/denom) if denom > 0 else None
                rows.append(dict(dose=dose, seed=seed, arm=arm, fd=cur["feature_fd"], pixel_mean=cur["pixel_mean"],
                                 prediction_shift=cur["prediction_shift"], post_pixel_shift=cur.get("pixel_shift"),
                                 fd_delta_to_clean=gap, recovery_fraction=recovery if arm in ARMS[3:] else None))
            src = load(base / "teacher" / f"s{seed}_{dose}.json")
            if (src["seed"],src["dose"],src["n"],src["signature"]) != (seed,dose,1000,manifest["signature"]):
                raise ValueError("Incomplete teacher probe")
            if [r["t"] for r in src["observations"]] != [50,500,950]:
                raise ValueError("Unexpected or missing teacher timestep")
            teacher.extend(dict(dose=dose, seed=seed, **r) for r in src["observations"])
    return rows, teacher


def plots(base, rows):
    index = {(r["dose"], r["seed"], r["arm"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6), sharex=True, sharey="row", layout="constrained",
                             gridspec_kw={"height_ratios":[1.35,1]})
    for col, dose in enumerate(("0.01", "0.03")):
        for i, metric in enumerate(("fd", "pixel_mean")):
            ax = axes[i, col]
            for seed, marker, color, shift in zip((17,29,43),("o","s","^"),("#267398","#c05527","#5a8464"),(-.075,0,.075)):
                vals = [index[dose,seed,a][metric] for a in ARMS]
                ax.plot(np.arange(len(ARMS))+shift, vals, color=color, lw=1.0, marker=marker, markersize=5,
                        alpha=.88, label=f"Seed {seed}")
            ax.set(xticks=range(len(ARMS)), xticklabels=LABELS)
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(axis="y", color="#ddd", linewidth=.65)
            ax.spines[["top","right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(("Feature FD (lower is better)", "Mean pixel value")[i])
        axes[0,col].set_title(f"Training-target offset +{dose}")
    axes[0,0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(base/"paired_sampling.png", dpi=170)
    plt.close(fig)
    # All panels use the first eight noise draws for training seed 17.
    arms = ("clean","biased","post_brightness","diagnosed_minus")
    names = ("Clean model","Biased model","Brightness matched","Predictions corrected")
    fig, axes = plt.subplots(len(arms), 2, figsize=(8.2, 3.6), layout="constrained")
    for i, (arm, label) in enumerate(zip(arms,names)):
        for j, dose in enumerate(("0.01", "0.03")):
            key = "s17_clean" if arm == "clean" else f"s17_{dose}_{arm}"
            with Image.open(base/"images"/f"{key}.png") as image:
                strip = np.asarray(image)[1:29, :]
            ax = axes[i,j]
            ax.imshow(strip, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(f"Offset +{dose}")
            if j == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=6)
    fig.savefig(base/"paired_samples.png", dpi=180)
    plt.close(fig)


def report(base, rows, teacher):
    text = ["# Sampling interventions on frozen MNIST diffusion models", "",
            "Each table cell spans the three paired training seeds 17, 29 and 43. Each condition used "
            "10,000 generated images, initial noise seed 5050, 100 DDIM steps and the original MNIST classifier. "
            "The same clean sample set is shared by both doses within a training seed.", "",
            "| Dose | Sampler condition | Feature FD | Pixel mean | FD gap closed |",
            "|---|---|---:|---:|---:|"]
    for dose in ("0.01","0.03"):
        for arm in ARMS:
            part = [r for r in rows if r["dose"]==dose and r["arm"]==arm]
            fracs = [r["recovery_fraction"] for r in part if r["recovery_fraction"] is not None]
            recovery = span([100*f for f in fracs], 1)+"%" if fracs else "—"
            text.append(f'| {dose} | {arm} | {span([r["fd"] for r in part])} | '
                        f'{span([r["pixel_mean"] for r in part], 4)} | {recovery} |')
    text.append("")
    for dose in ("0.01","0.03"):
        triple = {a:[r for r in rows if r["dose"] == dose and r["arm"] == a] for a in ARMS}
        contrasts = [o["fd"]-c["fd"] for o,c in zip(triple["clean_plus"], triple["clean"])]
        gains = [o["fd"]-b["fd"] for o,b in zip(triple["post_brightness"], triple["diagnosed_minus"])]
        text.append(f"At +{dose}, adding the dose to a correctly trained model changed feature FD by "
                    f"{span(contrasts)} relative to its paired clean run. The final-brightness control "
                    f"scored {span(gains)} FD units above the per-step estimated correction across the three seeds.")
        text.append("")
    text += ["", "The fraction of the gap closed is (biased FD − adjusted FD) / (biased FD − clean FD) "
             "within each training seed, reported when the denominator is positive. Values above 100% "
             "are possible if an adjusted model scores below its paired clean model. FD is the "
             "Fréchet distance in this MNIST classifier’s features. It is sensitive to the feature extractor "
             "and does not directly measure human judgments.", "",
             "The post-generation control selects one common shift for all final images of a condition by "
             "bisection after clipping to [0, 1]. This control uses the clean mean of the same training seed. "
             "The per-step interventions add their shift to the model's noise prediction before computing "
             "and clipping the clean-image estimate in each DDIM update.", "",
             "## Predictions on fixed validation inputs", "",
             "Each probe uses the same 1,000 held-out images at validation positions 1000–1999, "
             "with noise seed 79231. The difference is biased prediction minus clean prediction. "
             "Remaining RMS measures the pixelwise difference after removing the known training dose.", "",
             "| Dose | Timestep | Mean difference | Remaining RMS |", "|---|---:|---:|---:|"]
    for dose in ("0.01","0.03"):
        for t in (50,500,950):
            part = [r for r in teacher if r["dose"]==dose and r["t"]==t]
            text.append(f'| {dose} | {t} | {span([r["mean_difference"] for r in part], 5)} | '
                        f'{span([r["rmse_after_known_correction"] for r in part], 5)} |')
    text += ["", "[Paired results per seed](paired.csv) · [Teacher-forced results per seed](teacher.csv) · "
             "[Paired figure](paired_sampling.png) · [Paired sample strips](paired_samples.png) · "
             "[Sample grids](images) · [Input hashes](manifest.json) · "
             "[Replay audit](replay.json)", "",
             "The earlier pilot showed a brightness effect for one seed. The coefficients sent to the diagnosed "
             "arm were locked using anonymous loss-function calls before this sampling arm ran. The doses and "
             "training checkpoints were already known within the project.", ""]
    (base/"report.md").write_text("\n".join(text), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    base = p.parse_args().out
    rows, teacher = collect(base)
    csv_out(base/"paired.csv", rows)
    csv_out(base/"teacher.csv", teacher)
    plots(base, rows)
    report(base, rows, teacher)
    print(f"{len(rows)} paired table rows including shared clean controls; {len(teacher)} teacher records.")


if __name__ == "__main__":
    main()
