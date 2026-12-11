"""Exploratory black-box discriminators after the discovery run, without source inspection."""
import argparse
import json
from pathlib import Path

import torch
from oracle import coefficients, linear_betas
from target_api import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True,choices=("A","B"))
    ap.add_argument("--out",required=True,type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    constructor = load(args.label)
    betas = linear_betas(17, .01, .12)
    t = torch.arange(17)
    x = torch.full((17, 2, 3, 2), .375, dtype=torch.float64)
    eps = torch.full_like(x, -.125)
    a, s = coefficients(betas,t,x)
    xt = a*x+s*eps
    d = constructor(betas=betas.numpy(),model_mean_type="mean",model_var_type="fixed-small",loss_type="mse")
    q = d.q_mean_var(x,t)
    observed=q[2].double()
    record={"label":args.label,"phase":"exploratory_after_discovery","q_tuple3_max_vs_log_variance":float((observed-s.square().log()).abs().max()),
        "q_tuple3_max_vs_standard_deviation":float((observed-s).abs().max()),"q_t0_tuple3":float(observed[0].flatten()[0])}
    # For direct mean prediction, the first three outputs are allowed even when
    # the caller optionally asks for the inferred clean image as an additional output.
    yy=d.p_mean_var(lambda *_: x,xt,t,clip_denoised=False,return_pred=True)
    record["direct_mean_clip_false_predicted_clean_type"]=type(yy[3]).__name__
    record["direct_mean_clip_false_mean_max_vs_supplied"]=float((yy[0]-x).abs().max())
    for flag in (False,True):
        module=constructor(betas=betas.numpy(),model_mean_type="eps",model_var_type="fixed-small",loss_type="mse")
        try:
            y=module.p_mean_var(lambda *_: eps,xt,t,clip_denoised=flag,return_pred=True)
            record[f"eps_clip_{flag}"]={"outcome":"returned","x0_max_abs_error":float((y[3]-x).abs().max())}
        except Exception as exc:
            record[f"eps_clip_{flag}"]={"outcome":type(exc).__name__}
    args.out.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(record)


if __name__=="__main__":
    main()
