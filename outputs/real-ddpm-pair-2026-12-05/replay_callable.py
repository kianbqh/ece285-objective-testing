"""Replay the discovery follow-up on the anomalous direct-mean return type."""
import argparse
import torch
from oracle import linear_betas
from target_api import load

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=("A", "B"), required=True)
    args = ap.parse_args()
    diffusion = load(args.label)(linear_betas(17, .01, .12).numpy(), "mean", "fixed-small", "mse")
    x = torch.full((2, 2, 4, 4), .125, dtype=torch.float64)
    predicted = diffusion.p_mean_var(lambda *_: x, x, torch.tensor([2, 9]),
                                     clip_denoised=False, return_pred=True)[3]
    probe = torch.tensor([-.73, 2.48, 17.13])
    print({"returned_type": type(predicted).__name__,
           "call_returns_same_test_object": (predicted(probe) is probe) if callable(predicted) else None})
