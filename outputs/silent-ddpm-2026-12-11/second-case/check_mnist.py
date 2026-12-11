"""Fixed checkpoint cross-over on the original 1,000-step MNIST training schedule."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from case_api import build

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/"phase2/e3"))
import ddpm_behavior as behavior
sys.path.insert(0,str(ROOT/"phase2/followup"))
from gmm_fid import Classifier
torch.set_num_threads(4)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def run():
    saved=ROOT/"phase2/results/e3d/e3d_01"
    weights=saved/"traces/canonical_seed17_ema.pt"
    model=behavior.UNet().eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    clf=Classifier().eval()
    clf.load_state_dict(torch.load(saved/"classifier.pt",map_location="cpu",weights_only=True))
    p=ROOT/"pilot-week1/data/MNIST/raw/t10k-images-idx3-ubyte"
    x=torch.from_numpy(np.frombuffer(p.read_bytes()[16:],dtype=np.uint8).reshape(-1,1,28,28).copy()).float()/255
    order=torch.randperm(len(x),generator=torch.Generator().manual_seed(285))
    feats=lambda imgs: torch.cat([clf.features(batch) for batch in imgs.split(100)])
    ref=feats(x[order[:1000]])
    def describe(imgs):
        f=feats(imgs)
        return {"nearest_real_feature_distance":torch.cdist(f,ref).amin(1).mean().item(),
                "mean_confidence":clf.head(f).softmax(1).amax(1).mean().item(),
                "pixel_mean":imgs.mean().item(),"n_images":len(imgs)}
    summary={"checkpoint_sha256":sha(weights),"classifier_sha256":sha(saved/"classifier.pt"),
             "reference_1000":describe(x[order[1000:2000]]),"n_reference":1000,
             "condition":"ignored; the course model is unconditional", "rows":{}}
    canvas=Image.new("RGB",(1050,6*55+35),"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((12,5),"MNIST  |  same frozen denoiser, same paired initial noise, native ancestral sampling",fill="black")
    idx=0
    for seed in [17,29,43]:
        for label in "AB":
            case=build(label,steps=1000,beta_start=.0001,beta_end=.02,schedule="linear",device="cpu")
            b=torch.linspace(.0001,.02,1000)
            assert torch.equal(case.betas.reshape(-1),b)
            assert torch.allclose(case.alpha_bar.reshape(-1),(1-b).cumprod(0))
            start=time.monotonic()
            imgs=case.sample(lambda xx,t,labels:model(xx,t),batch=8,channels=1,condition=0,seed=seed).cpu()
            np.save(OUT/f"mnist-{label}-{seed}.npy",imgs.numpy())
            summary["rows"][f"{label}-{seed}"]=describe(imgs)
            print("MNIST",label,seed,round(time.monotonic()-start,1),flush=True)
            y=25+idx*55; draw.text((12,y+12),f"{label} | seed {seed}",fill="black")
            for j,img in enumerate(imgs):
                pic=Image.fromarray((img.squeeze().clamp(0,1).numpy()*255).astype(np.uint8)).resize((52,52),Image.Resampling.NEAREST)
                canvas.paste(pic,(103+j*60,y))
            idx+=1
            canvas.crop((0,0,590,idx*55+29)).save(OUT/"mnist-paired.png")
            (OUT/"mnist-results.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    run()
