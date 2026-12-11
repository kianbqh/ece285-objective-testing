"""Plot the pre-disclosure pairing and known mixture distribution."""
from pathlib import Path
import json
import os
out=Path(__file__).resolve().parent
cache=out.parents[2]/".local/silent-ddpm-20261211/compute/mpl"
cache.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

records=json.loads((out/"toy-results.json").read_text(encoding="utf-8"))
seeds=[17,29,43]
colors={"A":"#167a79","B":"#bd5a36"}
fig,axes=plt.subplots(1,3,figsize=(11.5,3.65),gridspec_kw={"width_ratios":[1,1.15,.9]})
for s,c in zip(seeds,["#30374b","#778197","#aeb8c6"]):
    a=np.asarray(records[f"A-{s}"]["training"]["native_losses"])
    b=np.asarray(records[f"B-{s}"]["training"]["native_losses"])
    assert np.array_equal(a,b)
    axes[0].plot(np.arange(1,301,10)+4.5,a.reshape(-1,10).mean(1),color=c,label=f"Seed {s}",lw=1.7)
axes[0].set(xlabel="Training update (10-step mean)",ylabel="Native loss",title="Same training trajectory")
axes[0].legend(fontsize=8,frameon=False)

grid=np.linspace(-1,1,401)
pdf=sum(w*np.exp(-.5*((grid-m)/.1)**2)/(.1*np.sqrt(2*np.pi)) for m,w in [(-.65,.35),(.45,.65)])
axes[1].plot(grid,pdf,color="#242b35",lw=1.7,ls="--",label="True density",zorder=5)
for l in "AB":
    data=np.concatenate([2*np.load(out/f"sample-{l}-oracle-{s}.npy").ravel()-1 for s in seeds])
    axes[1].hist(data,bins=np.linspace(-1,1,51),density=True,histtype="step",lw=1.6,color=colors[l],label=l)
axes[1].set(xlabel="Sampled pixel value",ylabel="Density",title="Exact denoiser, different samples",xlim=(-1.03,1.03))
axes[1].legend(frameon=False,fontsize=8)
for k,mode in enumerate(["trained","oracle"]):
    for s,jitter in zip(seeds,[-.035,0,.035]):
        y=[records[f"{l}-{s}"][mode]["W1"] for l in "AB"]
        xs=np.asarray([k-.16,k+.16])+jitter
        axes[2].plot(xs,y,color="#b2adab",lw=.9)
        for j,l in enumerate("AB"):
            axes[2].scatter(xs[j],y[j],color=colors[l],s=23,zorder=4,label=l if k==0 and s==17 else None)
axes[2].set(xticks=[0,1],xticklabels=["Trained","Exact"],xlim=(-.45,1.45),ylim=(0,.41),ylabel="1-Wasserstein distance",title="Paired quality across seeds")
axes[2].legend(frameon=False,fontsize=8,ncol=2,loc="upper left")
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.14)
    ax.title.set_fontsize(11)
fig.tight_layout(w_pad=1.3)
fig.savefig(out/"toy-paired.png",dpi=175,bbox_inches="tight")
plt.close(fig)
