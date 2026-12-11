"""Plot the held-out run's loss and unselected samples, alongside all three FD pairs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
COLORS = {"A": "#216679","B": "#b65430"}


def main():
    summary = json.loads((HERE/"05-all-metrics.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(10,6.4),layout="constrained")
    gs = fig.add_gridspec(2,2,height_ratios=[1.15,1])
    trace = fig.add_subplot(gs[0,0])
    quality = fig.add_subplot(gs[0,1])
    for label in ("A","B"):
        folder = HERE/"measurements"/f"{label}-463"
        with (folder/"loss.csv").open(newline="",encoding="utf-8") as f:
            values = np.array([float(r["own_training_loss"]) for r in csv.DictReader(f)])
        means = values.reshape(-1,100).mean(axis=1)
        trace.plot(np.arange(50,len(values),100),means,color=COLORS[label],lw=2,label=label)
        ax = fig.add_subplot(gs[1,0 if label=="A" else 1])
        ax.imshow(Image.open(folder/"samples.png"),cmap="gray",interpolation="nearest")
        ax.set_title(f"{label}  |  first 32 samples, held-out seed",fontsize=11,loc="left")
        ax.axis("off")
    trace.set_title("Native training loss · held-out seed",loc="left",fontsize=12)
    trace.set_xlabel("Optimizer step (100-step means)")
    trace.set_yscale("log")
    trace.set_ylabel("Native loss (log scale)")
    trace.legend(frameon=False)
    for row in summary:
        seed,va,vb = row["seed"],row["distance_A"],row["distance_B"]
        ix = [r["seed"] for r in summary].index(seed)
        quality.plot([ix-.1,ix+.1],[va,vb],color="#999999",zorder=1)
        quality.scatter(ix-.1,va,c=COLORS["A"],s=55,zorder=2)
        quality.scatter(ix+.1,vb,c=COLORS["B"],s=55,zorder=2)
    quality.set_xlim(-.45,len(summary)-.55)
    quality.set_xticks(range(len(summary)),[str(r["seed"]) for r in summary])
    quality.set_xlabel("Paired training seed")
    quality.set_ylabel("MNIST feature FD (lower is better)")
    quality.set_title("Generation quality · 2,048 samples per run",loc="left",fontsize=12)
    for ax in (trace,quality):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#dddddd",lw=.65)
        ax.set_axisbelow(True)
    fig.savefig(HERE/"comparison.png",dpi=175,bbox_inches="tight")


if __name__ == "__main__":
    main()
