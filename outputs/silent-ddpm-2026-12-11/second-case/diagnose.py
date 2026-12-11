"""Blind case 2. Native operations are called via the public case_api only."""
import argparse
import contextlib
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from case_api import build

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SEEDS = [17,29,43]
T = 80
DEVICE = "cpu"


def save(name, record):
    (OUT/name).write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def g(seed):
    return torch.Generator().manual_seed(seed)


def mix(shape, gen):
    return torch.where(torch.rand(shape, generator=gen) < .35, -.65, .45) + .10*torch.randn(shape, generator=gen)


def coeff(values, t):
    return values[t].reshape(-1,1,1,1)


def oracle(x, t, ab):
    a = coeff(ab,t)
    v = (1-a) + a * .01
    d0 = x + .65*a.sqrt()
    d1 = x - .45*a.sqrt()
    p0 = torch.sigmoid(math.log(.35/.65)+(d1.square()-d0.square())/(2*v))
    return (1-a).sqrt()/v*(p0*d0 + (1-p0)*d1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,x,t,*unused):
        time = t.float().reshape(-1,1,1,1)/(T-1)
        f = [x,time.expand_as(x)]
        for k in [1,2,4]:
            angle = math.pi*k*time
            f.extend([angle.sin().expand_as(x),angle.cos().expand_as(x)])
        return self.net(torch.stack(f,-1)).squeeze(-1)


def build_main(label):
    return build(label,steps=T,beta_start=.0001,beta_end=.15,device=DEVICE,schedule="linear")


def math_checks(label, schedule, steps, beta_end):
    case = build(label,steps=steps,beta_start=.0001,beta_end=beta_end,device=DEVICE,schedule=schedule)
    beta, ab = case.betas.cpu().flatten(),case.alpha_bar.cpu().flatten()
    err = lambda x: x.abs().max().item()
    x0 = torch.tensor([-1.,-.3,.4,1.]).reshape(4,1,1,1).repeat(1,1,3,3)
    t = torch.tensor([1,steps//4,steps//2,steps-1])
    noise = torch.linspace(-3,3,x0.numel()).reshape_as(x0)
    xt, eps = case.forward_noise(x0,t,noise)
    pred = torch.linspace(2,-2,x0.numel()).reshape_as(x0).requires_grad_(True)
    loss = case.loss(pred,eps)
    grad, = torch.autograd.grad(loss,pred)
    output = {"schedule":schedule,"steps":steps,"beta_curve_err":err(beta-torch.linspace(.0001,beta_end,steps)) if schedule=="linear" else None,
              "cumprod_err":err(ab-(1-beta).cumprod(0)),"input_err":err(xt-(coeff(ab,t).sqrt()*x0+(1-coeff(ab,t)).sqrt()*noise)),
              "target_err":err(eps-noise),"loss_err":abs(float(loss.detach()-(pred.detach()-noise).square().mean())),
              "grad_err":err(grad-2*(pred.detach()-noise)/noise.numel()),"reverse":[]}
    for i in [1,steps//4,steps//2,steps-1]:
        x = torch.tensor([-3.,-1.6,-1.,-.3,0.,.3,1.,1.6,3.]).view(1,1,3,3).repeat(3,1,1,1)
        p = torch.tensor([0.,-1.,1.]).view(3,1,1,1).expand_as(x)
        z = torch.ones_like(x)
        b, a, bar, prev = beta[i],1-beta[i],ab[i],ab[i-1]
        mu = (x-b*p/(1-bar).sqrt())/a.sqrt()
        x0hat = (x-(1-bar).sqrt()*p)/bar.sqrt()
        cp0 = b*prev.sqrt()/(1-bar)
        cpx = a.sqrt()*(1-prev)/(1-bar)
        small = (b*(1-prev)/(1-bar)).sqrt()
        v0 = case.step(x.clone(),i,p.clone(),torch.zeros_like(x))
        vp = case.step(x.clone(),i,p.clone(),z.clone())
        vm = case.step(x.clone(),i,p.clone(),-z.clone())
        info = {"t":i,"mu_raw_err":err(v0-mu),"mu_clipped_x0_err":err(v0-cp0*x0hat.clamp(-1,1)-cpx*x),
                "clip_after_mu_err":err(v0-mu.clamp(-1,1)),"range":[v0.min().item(),v0.max().item()],
                "abs_innov_small_err":err((vp-vm)/2-small),"abs_innov_large_err":err((vp-vm)/2-b.sqrt()),
                "innovation_symmetry_err":err((vp+vm)/2-v0),"x":x[0].flatten().tolist(),"zero_eps_mu":v0[0].flatten().tolist(),
                "epsilon_minus_one_mu":v0[1].flatten().tolist(),"positive_innovation_zero_eps":vp[0].flatten().tolist(),
                "negative_innovation_zero_eps":vm[0].flatten().tolist()}
        output["reverse"].append(info)
    return output


@torch.no_grad()
def score(images, truth):
    x = images.flatten().cpu().float()
    probs=(torch.arange(x.numel())+.5)/x.numel()
    ref = truth[((probs*truth.numel()).long()).clamp(max=truth.numel()-1)]
    return {"n":x.numel(),"W1":(x.sort().values-ref).abs().mean().item(),"negative_mass":(x<-.10).float().mean().item(),
            "mean":x.mean().item(),"std":x.std(unbiased=False).item(),"min":x.min().item(),"max":x.max().item()}


@torch.no_grad()
def reference(case, seed):
    gen = g(seed)
    x = torch.randn((8,1,28,28),generator=gen)
    b,ab=case.betas.reshape(-1),case.alpha_bar.reshape(-1)
    for i in reversed(range(T)):
        time_idx = torch.full((len(x),),i,dtype=torch.long)
        eps=oracle(x,time_idx,ab)
        mu=(x-b[i]*eps/(1-ab[i]).sqrt())/(1-b[i]).sqrt()
        std=(b[i]*(1-ab[i-1])/(1-ab[i])).sqrt() if i else 0.
        x=mu+std*torch.randn(x.shape,generator=gen)
    return x.clamp(-1,1)


def sample(case, label, seed, fn, mode):
    calls=[]
    def predictor(x,t,*args):
        calls.append([int(t.min()),float(x.min()),float(x.max())])
        return fn(x,t)
    with torch.no_grad():
        value=case.sample(predictor,batch=8,channels=1,condition=0,seed=seed)
    np.save(OUT/f"sample-{label}-{mode}-{seed}.npy",value.cpu().numpy())
    return 2*value-1,calls


def train(case,label,seed):
    torch.manual_seed(seed)
    net=Model()
    optim=torch.optim.Adam(net.parameters(),lr=.003)
    gen=g(seed+1000)
    losses=[]
    maxgrad=0.
    for step in range(300):
        x=mix((256,1,1,1),gen)
        t=torch.randint(T,(len(x),),generator=gen)
        noise=torch.randn(x.shape,generator=gen)
        xt,target=case.forward_noise(x,t,noise)
        pred=net(xt,t)
        loss=case.loss(pred,target)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        gradnorm=sum(float(p.grad.square().sum()) for p in net.parameters())**.5
        if not math.isfinite(gradnorm) or not torch.isfinite(loss):
            raise RuntimeError("Non-finite training")
        maxgrad=max(maxgrad,gradnorm)
        optim.step()
        losses.append(float(loss.detach()))
    gen=g(11991)
    x=mix((4096,1,1,1),gen)
    t=torch.randint(T,(len(x),),generator=gen)
    noise=torch.randn(x.shape,generator=gen)
    ab=case.alpha_bar.reshape(-1)
    xt=coeff(ab,t).sqrt()*x+(1-coeff(ab,t)).sqrt()*noise
    with torch.no_grad():
        mse=float((net(xt,t)-noise).square().mean())
    h=hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().contiguous().numpy().tobytes())
    return net,{"native_losses":losses,"first50":float(np.mean(losses[:50])),"last50":float(np.mean(losses[-50:])),
                "heldout_mse":mse,"weights_sha256":h.hexdigest(),"max_grad_norm":maxgrad}


def run_main():
    torch.set_num_threads(2)
    truth=mix((131072,),g(874)).sort().values
    scores={}
    for label in ["A","B"]:
        diag=[math_checks(label,*config) for config in [("linear",80,.15),("linear",1000,.02),("cosine",80,.15)]]
        save(f"math-{label}.json",diag)
        case=build_main(label)
        for seed in SEEDS:
            print("toy",label,seed,flush=True)
            net,training=train(case,label,seed)
            ab=case.alpha_bar.reshape(-1)
            row={"label":label,"seed":seed,"training":training}
            for mode,fn in [("oracle",lambda x,t:oracle(x,t,ab)),("trained",net)]:
                model_x,trace=sample(case,label,seed,fn,mode)
                row[mode]=score(model_x,truth)
                row[mode]["trace"]=trace
            row["reference"]=score(reference(case,seed),truth)
            scores[f"{label}-{seed}"]=row
            save("toy-results.json",scores)


if __name__ == "__main__":
    run_main()
