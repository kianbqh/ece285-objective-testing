"""Run one alias per process; no implementation body or version history is inspected."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent


class ProbeNet(nn.Module):
    channels = 1
    out_dim = 1
    self_condition = False
    random_or_learned_sinusoidal_cond = False
    learned_variance = False

    def __init__(self):
        super().__init__()
        self.prediction = torch.tensor(0.)
        self.observed_x = None
        self.observed_t = None

    def forward(self, x, t, *args, **kwargs):
        self.observed_x = x.detach()
        self.observed_t = t.detach()
        return self.prediction


def alpha_schedule(steps):
    edges = torch.arange(steps + 1, dtype=torch.float64) / steps
    cosine = torch.cos((edges + .008) / 1.008 * math.pi / 2).square()
    beta = (1-cosine[1:] / cosine[:-1]).clamp(0, .999)
    return (1-beta).cumprod(0)


def one_probe(model, net, seed, time_index, objective, clipped, schedule):
    fixture = torch.Generator().manual_seed(seed)
    x0 = torch.rand((3, 1, 8, 8), generator=fixture).mul(2).sub(1)
    eps = torch.randn(x0.shape, generator=fixture)
    spatial = .2 + .17 * torch.randn(x0.shape, generator=fixture)
    t = torch.full((len(x0),), time_index, dtype=torch.long)
    retention = float(schedule[time_index])
    a, s = math.sqrt(retention), math.sqrt(1-retention)
    snr = retention/(1-retention)
    target = {"pred_noise": eps, "pred_x0": x0, "pred_v": a*eps-s*x0}[objective]
    expected_input = a*x0 + s*eps
    w = {"pred_noise": 1., "pred_x0": snr, "pred_v": retention}[objective]
    if clipped:
        w *= min(snr,5.)/snr

    def evaluate(p):
        net.prediction = p
        return model.p_losses(x0, t, noise=eps)

    center = float(evaluate(target))
    loss_left = float(evaluate(target-.05))
    loss_right = float(evaluate(target+.05))
    curvature = loss_left+loss_right-2*center
    measured_center = .025*(loss_left-loss_right)/curvature if curvature > 1e-14 else None
    observed_w = float(evaluate(target+.2))/.04
    p = (target + spatial).requires_grad_()
    actual_loss = evaluate(p)
    actual_grad, = torch.autograd.grad(actual_loss, p)
    expected_loss = float((p.detach()-target).double().square().mean())*w
    expected_grad = (p.detach()-target).double()*(2*w/p.numel())
    grad_err = float((actual_grad.double()-expected_grad).abs().max())
    def agrees(actual, expected):
        return abs(actual-expected) <= 2e-5+5e-4*abs(expected)
    return {
        "seed": seed, "t": time_index, "objective": objective, "min_snr": clipped,
        "snr": snr, "observed_weight": observed_w, "reference_weight": w,
        "weight_pass": agrees(observed_w,w), "reference_xt_max_error": float((net.observed_x-expected_input).abs().max()),
        "time_arguments_match": torch.equal(net.observed_t,t),
        "three_losses": [loss_left,center,loss_right], "uniform_target_shift": measured_center,
        "loss_at_target": center, "spatial_loss": float(actual_loss.detach()),
        "reference_loss": expected_loss, "spatial_loss_pass": agrees(float(actual_loss.detach()),expected_loss),
        "gradient_max_abs_error": grad_err, "gradient_match": bool(torch.allclose(actual_grad.double(),
                                                            expected_grad,atol=2e-5,rtol=5e-4)),
    }


def main():
    from target_api import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["A","B"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    torch.set_num_threads(2)
    steps = 100
    schedule = alpha_schedule(steps)
    try:
        diffusion = load(args.label)
    except Exception as exc:
        print("Blind import unavailable:",type(exc).__name__,getattr(exc,"name",""),flush=True)
        raise SystemExit(2) from None
    rows = []
    for objective in ("pred_noise","pred_x0","pred_v"):
        for clipped in (False,True):
            net = ProbeNet()
            try:
                model = diffusion(net, image_size=8, timesteps=steps, beta_schedule="cosine", loss_type="l2",
                                  objective=objective, min_snr_loss_weight=clipped, min_snr_gamma=5.)
            except Exception as exc:
                rows.append({"objective":objective,"min_snr":clipped,"constructor_error":type(exc).__name__})
                continue
            for seed in (71,817):
                for t in (0,8,20,40,65,90):
                    try:
                        rows.append(one_probe(model,net,seed,t,objective,clipped,schedule))
                    except Exception as exc:
                        rows.append({"seed":seed,"t":t,"objective":objective,"min_snr":clipped,
                                     "call_error":type(exc).__name__})
    record = {"label":args.label,"utc":datetime.now(timezone.utc).isoformat(),
              "python_torch":torch.__version__, "rows":rows,
              "sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                        [Path(__file__),HERE/"objective_plan.md",HERE/"target_api.py"]}}
    args.out.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for obj in ("pred_noise","pred_x0","pred_v"):
        for clipped in (False,True):
            select=[r for r in rows if r["objective"]==obj and r["min_snr"]==clipped]
            print(obj, clipped, [(r.get("t"),round(r.get("observed_weight",0),6),
                                  r.get("weight_pass"),r.get("constructor_error",r.get("call_error")))
                                 for r in select if r.get("seed") in (71,None)])


if __name__=="__main__":
    main()
