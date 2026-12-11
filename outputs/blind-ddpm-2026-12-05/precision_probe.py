"""Post-discovery black-box check of forward coefficients, separate from primary criteria."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import torch


def compare(actual, expected):
    assert tuple(actual.shape) == (100, 1, 1, 1)
    flat = actual.reshape(-1).double()
    reference = torch.tensor(expected, dtype=torch.float64)
    cast_reference = reference.float().double()
    diff64 = (flat - reference).abs()
    diff32 = (flat - cast_reference).abs()
    return {
        "returned_dtype": str(actual.dtype),
        "matches_double_reference_exactly": int(torch.count_nonzero(diff64 == 0)),
        "matches_float32_rounded_reference_exactly": int(torch.count_nonzero(diff32 == 0)),
        "max_absolute_error_vs_double": float(diff64.max()),
        "max_absolute_error_vs_float32_rounded": float(diff32.max()),
        "coefficients": [{"t": t, "actual": float(flat[t]), "reference": float(reference[t]),
                          "float32_rounded_reference": float(cast_reference[t])} for t in range(100)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    target = args.upstream.resolve()
    sha = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    if sha != "1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5":
        raise ValueError("Unexpected upstream revision")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(target))
    from improved_diffusion.gaussian_diffusion import GaussianDiffusion, LossType, ModelMeanType, ModelVarType

    betas = np.linspace(0.0005, 0.02, 100, dtype=np.float64)
    gd = GaussianDiffusion(betas=betas, model_mean_type=ModelMeanType.EPSILON,
                           model_var_type=ModelVarType.FIXED_SMALL, loss_type=LossType.MSE,
                           rescale_timesteps=False)
    gain, noise_gain = [], []
    cumulative = 1.0
    for beta in betas:
        cumulative *= 1.0 - float(beta)
        gain.append(math.sqrt(cumulative))
        noise_gain.append(math.sqrt(1.0 - cumulative))
    ones = torch.ones((100, 1, 1, 1), dtype=torch.float64)
    zero = torch.zeros_like(ones)
    times = torch.arange(100, dtype=torch.long)
    signal = gd.q_sample(ones, times, noise=zero)
    noise = gd.q_sample(zero, times, noise=ones)
    outcome = {
        "stage": "exploratory_after_discovery_before_source_reveal",
        "primary_gate_changed": False,
        "scope": "Forward q_sample coefficients on the frozen 100-step schedule only",
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_revision": sha,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_dtype": str(ones.dtype), "device": str(ones.device),
        "signal_gain": compare(signal, gain),
        "noise_gain": compare(noise, noise_gain),
    }
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(outcome, output, indent=2)
        output.write("\n")
    print({k:{i:v for i,v in outcome[k].items() if i != "coefficients"} for k in ("signal_gain", "noise_gain")})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise SystemExit(type(e).__name__ + ": " + str(e))
