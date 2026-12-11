"""Anonymous DDPM VLB evaluator. No source bodies, Git metadata or tracebacks are read."""
import argparse
import hashlib
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from target_api import load

D = torch.float64
MEANS = ("eps", "x_0", "mean")
VARS = ("fixed-small", "fixed-large", "learned")
SEEDS = {"discovery": (73, 191, 359), "holdout": (487, 619)}


def compare(a, b):
    if a.shape != b.shape:
        return {"pass": False, "reason": "shape mismatch", "shapes":[list(a.shape), list(b.shape)]}
    a, b = a.detach().double(), b.detach().double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return {"pass": False, "reason":"nonfinite"}
    return {"pass": bool(torch.allclose(a,b,atol=2e-6,rtol=2e-5)),
            "max_abs": (a-b).abs().max().item(), "reference_signal":b.abs().max().item()}


def moments(result):
    if isinstance(result,dict):
        for keys in (("mean","variance","log_variance"),("model_mean","model_var","model_logvar"),
                     ("mean","var","logvar")):
            if all(k in result for k in keys):
                return tuple(result[k] for k in keys)
        raise KeyError("unnamed reverse outputs")
    if isinstance(result,(tuple,list)) and len(result)>=3:
        return result[0],result[1],result[2]
    raise TypeError("unsupported public reverse output")


def per_image(x):
    return x.flatten(1).mean(1)


def kl(mq, vq, mp, logvp):
    return per_image(.5*(logvp-vq.log() + (vq+(mq-mp).square())*torch.exp(-logvp)-1))/math.log(2)


def discrete_nll(x, m, logv, approximate):
    center = x-m
    inv_std = (-.5*logv).exp()
    lo,hi = (center-1/255)*inv_std, (center+1/255)*inv_std
    def cdf(z):
        if approximate:
            return .5*(1+torch.tanh(math.sqrt(2/math.pi)*(z+.044715*z.pow(3))))
        return .5*(1+torch.erf(z/math.sqrt(2)))
    low,high=cdf(lo),cdf(hi)
    ps=torch.where(x<-.999,high,torch.where(x>.999,1-low,high-low))
    return -per_image(ps.clamp(min=1e-12).log())/math.log(2)


def inputs(seed, first):
    rng=torch.Generator().manual_seed(seed)
    n=3+seed%2
    size=(n,2,3+seed%3,4+seed%5)
    betas=np.linspace(.025,.08,12,dtype=np.float64)
    tb=torch.as_tensor(betas)
    t=torch.zeros(n,dtype=torch.long) if first else torch.tensor([1,3+seed%4,8,11][:n])
    def volume(v):
        return v[t].reshape(n,1,1,1)
    abar=(1-tb).cumprod(0)
    a,s=volume(abar.sqrt()), volume((1-abar).sqrt())
    previous=torch.cat((torch.ones(1,dtype=D),abar[:-1]))
    denom=1-volume(abar)
    # Conditional Gaussian via a one-step observation; first step has zero prior variance.
    vp0=1-volume(previous)
    gain=(1-volume(tb)).sqrt()*vp0/denom
    coef_x=volume(previous.sqrt())*(1-gain*(1-volume(tb)).sqrt())
    vq=(1-gain*(1-volume(tb)).sqrt())*vp0
    x0=.55*torch.randn(size,dtype=D,generator=rng).tanh()
    eps=torch.randn(size,dtype=D,generator=rng)
    xt=a*x0+s*eps
    mq=coef_x*x0+gain*xt
    shifted=x0+.025+.017*torch.randn(size,dtype=D,generator=rng).tanh()
    return betas,t,tb,a,s,coef_x,gain,vq,x0,eps,xt,mq,shifted


def evaluate_case(cls, seed, mean, var, first):
    b,t,tb,a,s,c,g,vq,x0,e,xt,mq,shifted=inputs(seed,first)
    row={"seed":seed,"mean":mean,"var":var,"t":t.tolist(),"train_checks":{},"hypotheses":{}}
    cfg=cls(betas=b,model_mean_type=mean,model_var_type=var,loss_type="kl")
    if mean=="eps": pre=(xt-a*shifted)/s
    elif mean=="x_0": pre=shifted
    else: pre=c*shifted+g*xt
    if var=="learned":
        # Finite, nonconstant second channels for either log-variance convention.
        second=-.3+.15*xt.tanh()
        pre=torch.cat((pre,second),dim=1)
    pred=pre.detach().clone().requires_grad_()
    def net(*args,**kwargs): return pred
    stage="training"
    try:
        actual=cfg.train_losses(net,x0,t,noise=e)
        if isinstance(actual,dict):
            actual=actual["loss"]
        row["shape"]=list(actual.shape)
        row["train_output"]=actual.detach().double().tolist()
        if actual.shape!=(len(t),) or not torch.isfinite(actual).all():
            row["discrete_error"]="bad training output shape or nonfinite"
            return row
        mul=torch.linspace(.7,1.3,len(t),dtype=D)
        stage="training gradient"
        grad=torch.autograd.grad((actual*mul).sum(),pred)[0]
        row["nonzero_gradient"]=int(torch.count_nonzero(grad))
        stage="independent reference and reverse"
        # Raw model prediction is expressively equivalent but never comes from the tested objective.
        p=pred[:,:x0.shape[1]]
        if mean=="eps": mp=c*((xt-s*p)/a)+g*xt
        elif mean=="x_0": mp=c*p+g*xt
        else: mp=p
        res=cfg.p_mean_var(net,xt,t,clip_denoised=False,return_pred=False)
        pm,pv,lv=moments(res)
        row["train_checks"]["expected_reverse_mean"]=compare(pm,mp)
        stage="decoder" if first else "KL"
        if first:
            row["hypotheses"]["decoder_bits_exact"]=compare(actual,discrete_nll(x0,pm,lv,False))
            row["hypotheses"]["decoder_bits_tanh"]=compare(actual,discrete_nll(x0,pm,lv,True))
            return row
        public_ref=kl(mq,vq,pm,lv)
        expected_grad=torch.autograd.grad((public_ref*mul).sum(),pred,retain_graph=True)[0]
        row["train_checks"]["kl_from_reverse_moments"]=compare(actual,public_ref)
        row["train_checks"]["gradient_from_reverse_moments"]=compare(grad,expected_grad)
        beta_t=tb[t].reshape(len(t),1,1,1)
        scales={}
        if var=="learned":
            z=pred[:,x0.shape[1]:]
            portion=(z+1)/2
            scales={"direct_log_variance":z,"learned_range":(1-portion)*vq.log()+portion*beta_t.log()}
        elif var=="fixed-small": scales={"declared_fixed_variance":vq.log()}
        else: scales={"declared_fixed_variance":beta_t.log()}
        for key,logv in scales.items():
            ref=kl(mq,vq,mp,logv)
            expected_grad=torch.autograd.grad((ref*mul).sum(),pred,retain_graph=True)[0]
            dest=row["hypotheses"] if var=="learned" else row["train_checks"]
            dest[key+"_loss"]=compare(actual,ref)
            dest[key+"_grad"]=compare(grad,expected_grad)
            dest[key+"_reverse_var"]=compare(pv.expand_as(mp),logv.exp().expand_as(mp))
    except Exception as ex:
        row["error"]={"stage":stage,"type":type(ex).__name__}
    return row


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--label",required=True,choices=("A","B"))
    ap.add_argument("--stage",required=True,choices=SEEDS)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Do not overwrite prior blind observations")
    torch.set_num_threads(1)
    results=[]
    record={"label":args.label,"stage":args.stage,"utc":datetime.now(timezone.utc).isoformat(),
            "script_hash":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rows":results}
    try:
        gaussian=load(args.label)
        for seed,mean,var,first in itertools.product(SEEDS[args.stage],MEANS,VARS,(False,True)):
            try: row=evaluate_case(gaussian,seed,mean,var,first)
            except Exception as ex:
                row={"seed":seed,"mean":mean,"var":var,"first":first,
                     "error":{"stage":"construct","type":type(ex).__name__}}
            results.append(row)
    except Exception as ex:
        record["environment_error"]=type(ex).__name__
    args.out.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(args.label,args.stage,"rows",len(results),"row_errors",sum("error" in r for r in results),
          "env",record.get("environment_error"),"primary_failures",
          sum(not c["pass"] for r in results for c in r.get("train_checks",{}).values()))

if __name__=="__main__":
    main()
