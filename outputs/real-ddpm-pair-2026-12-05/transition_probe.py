"""Blind behavior probes for forward and single-step reverse diffusion."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from oracle import coefficients, linear_betas

HERE = Path(__file__).resolve().parent
SEEDS = {"discovery": (73, 191, 359), "holdout": (487, 619)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def posterior(betas, x0, xt, t):
    # Conditional Gaussian using precision of the prior plus the observation.
    beta = betas[t, None, None, None]
    previous = torch.cat((torch.ones_like(betas[:1]), torch.cumprod(1 - betas, 0)[:-1]))[t, None, None, None]
    denom = (1 - beta) * (1 - previous) + beta
    mean = (beta * previous.sqrt() * x0 + (1 - previous) * (1 - beta).sqrt() * xt) / denom
    variance = beta * (1 - previous) / denom
    return mean, variance


def compare(result, name, actual, wanted, mask=None, required=True):
    row = {"name": name, "required": required}
    if not isinstance(actual, torch.Tensor):
        row.update(status="unobserved")
        result.append(row)
        return
    a = actual.detach().double()
    w = wanted.double()
    row["returned_shape"] = list(a.shape)
    try:
        a, w = torch.broadcast_tensors(a, w)
        if mask is not None:
            a, w = a[mask], w[mask]
        diff = (a - w).abs()
        row.update(max_abs=float(diff.max()) if bool(torch.isfinite(diff).all()) else None,
                   status="pass" if torch.allclose(a, w, rtol=2e-5, atol=2e-6) else "differ")
    except (RuntimeError, IndexError):
        row["status"] = "shape_error"
    result.append(row)


def gaussian_parts(output, return_pred):
    if isinstance(output, dict):
        return (output.get("mean", output.get("model_mean")),
                output.get("variance", output.get("var")),
                output.get("log_variance", output.get("log_var")),
                output.get("pred_xstart", output.get("pred_x_0", output.get("pred_x0"))))
    if isinstance(output, (tuple, list)) and len(output) in ((4,) if return_pred else (3,)):
        return (*output, None) if len(output) == 3 else tuple(output)
    raise TypeError("Unsupported public Gaussian parameter container")


def batch(diffusion_type, seed, stage):
    rng = torch.Generator().manual_seed(seed)
    h = (4, 7, 10)[SEEDS["discovery"].index(seed)] if stage == "discovery" else (6, 9)[SEEDS["holdout"].index(seed)]
    time_ids = [0, 1, 6, 13, 16] if stage == "discovery" else [0, 3, 8, 16]
    t = torch.tensor(time_ids)
    shape = (len(t), 2, h, h + 1)
    x0 = (torch.randn(shape, dtype=torch.float64, generator=rng) * 1.4 + .14).tanh()
    eps = torch.randn(shape, dtype=torch.float64, generator=rng) - .15
    betas = linear_betas(17, .01, .12)
    a, s = coefficients(betas, t, x0)
    xt = a * x0 + s * eps
    mean, var = posterior(betas, x0, xt, t)
    rows = []
    batch_info = {"seed": seed, "shape": list(shape), "t": time_ids, "checks": rows}
    def configured(mean_type, var_type):
        return diffusion_type(betas=betas.numpy().copy(), model_mean_type=mean_type,
                              model_var_type=var_type, loss_type="kl" if var_type=="learned" else "mse")
    def attempt(name, function):
        try:
            function()
        except Exception as exc:
            rows.append({"name": name, "required": True, "status": "exception", "error": type(exc).__name__})
    def forward():
        source = configured("eps", "fixed-small")
        compare(rows, "q.sample", source.q_sample(x0,t,noise=eps), xt)
        zmean,zvar,zlog,_ = gaussian_parts(source.q_mean_var(x0,t),False)
        compare(rows, "q.mean", zmean, a*x0)
        compare(rows, "q.var", zvar, s.square().expand_as(xt))
        compare(rows, "q.log_var", zlog, s.square().log().expand_as(xt))
    def post():
        source = configured("eps", "fixed-small")
        u,v,lg,_ = gaussian_parts(source.q_posterior_mean_var(x0, xt, t),False)
        compare(rows,"q_posterior.mean",u,mean)
        compare(rows,"q_posterior.var",v,var.expand_as(xt))
        compare(rows,"q_posterior.log_var_interior",lg,var.log().expand_as(xt),t>0)
    attempt("q.forward_interface",forward)
    attempt("q.posterior_interface",post)

    def reverse(mean_type,var_type,clip,tag):
        model = configured(mean_type,var_type)
        requested_x0=x0*1.4+.18
        requested_mean=posterior(betas,requested_x0,xt,t)[0]
        pred = {"eps":(xt-a*requested_x0)/s,"x_0":requested_x0,"mean":requested_mean}[mean_type]
        log_v = torch.log(torch.tensor(.09,dtype=eps.dtype)) + .03 * torch.tanh(x0)
        def denoiser(input_image, input_t):
            compare(rows, tag + ".denoiser_input", input_image, xt)
            compare(rows, tag + ".denoiser_time", input_t, t)
            return torch.cat((pred,log_v),dim=1) if var_type=="learned" else pred
        output=model.p_mean_var(denoiser,xt,t,clip_denoised=clip,return_pred=True)
        u,v,lg,raw_x0=gaussian_parts(output,True)
        expected_x0=requested_x0.clamp(-1,1) if clip else requested_x0
        expected_mean=posterior(betas,expected_x0,xt,t)[0]
        compare(rows,tag+".x0",raw_x0,expected_x0)
        if mean_type=="mean" and clip:
            compare(rows,tag+".returned_mean_equals_direct_prediction",u,requested_mean,required=False)
            compare(rows,tag+".returned_mean_equals_clipped_posterior",u,expected_mean,required=False)
        else:
            compare(rows,tag+".mean",u,expected_mean)
        if var_type in ("fixed-small","fixed-large"):
            variance=var if var_type=="fixed-small" else betas[t,None,None,None]
            compare(rows,tag+".var",v,variance.expand_as(xt),None if var_type=="fixed-small" else t>0)
            compare(rows,tag+".log_var_interior",lg,variance.log().expand_as(xt),t>0)
        else:
            compare(rows,tag+".log_var_identity",lg,log_v,required=False)
            compare(rows,tag+".variance_exp",v,log_v.exp(),required=False)
        if isinstance(lg,torch.Tensor) and isinstance(v,torch.Tensor):
            compare(rows,tag+".log_and_var_consistent_interior",lg.exp(),v,t>0)
    for mean_type in ("eps","x_0","mean"):
        for var_type in ("fixed-small","fixed-large","learned"):
            for clip in (False, True):
                tag=f"p.{mean_type}.{var_type}.clip{int(clip)}"
                attempt(tag+".interface",lambda: reverse(mean_type,var_type,clip,tag))
    return batch_info


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--label",choices=("A","B"),required=True)
    ap.add_argument("--stage",choices=SEEDS,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    record={"label":args.label,"stage":args.stage,"utc":datetime.now(timezone.utc).isoformat(),
            "probe_sha256":digest(Path(__file__)),"protocol_sha256":digest(HERE/"transition-protocol.md"),
            "oracle_sha256":digest(HERE/"oracle.py"),"batches":[]}
    try:
        torch.set_num_threads(1)
        from target_api import load
        diffusion_type = load(args.label)
        for seed in SEEDS[args.stage]:
            record["batches"].append(batch(diffusion_type,seed,args.stage))
    except Exception as exc:
        record["unresolved_interface_error"]=type(exc).__name__
    rows=[x for b in record["batches"] for x in b["checks"]]
    statuses=sorted({r["status"] for r in rows if r["required"]})
    record["required_counts"]={key:sum(r["required"] and r["status"]==key for r in rows) for key in statuses}
    args.out.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(args.label,args.stage,record["required_counts"],record.get("unresolved_interface_error"))


if __name__=="__main__":
    main()
