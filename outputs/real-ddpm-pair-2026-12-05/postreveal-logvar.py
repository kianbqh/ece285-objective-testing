"""Replay the later, separate issue #9 fix on the original pair of Git objects."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from target_api import load

FIX = "5a2566e1583aa442ed0d5ea414da7c1d6d38261f"
PARENT = "9a8ecb57cf1ab2dca04ba1135b09992d456108a8"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repository", type=Path, required=True)
    ap.add_argument("--snapshot-dir", type=Path, required=True)
    ap.add_argument("--stage", choices=("parent", "fix"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    def git(*a):
        return subprocess.check_output(["git", "-C", str(args.repository), *a])
    if git("rev-parse", FIX+"^").decode().strip()!=PARENT:
        raise ValueError("Unexpected parent")
    commit = PARENT if args.stage=="parent" else FIX
    alias = "A" if args.stage=="parent" else "B"  # Internal loader namespace only.
    dest = args.snapshot_dir / alias / "ddpm_torch"
    dest.mkdir(parents=True, exist_ok=True)
    blobs = {}
    for name in ("diffusion.py","functions.py"):
        obj = commit+":ddpm_torch/"+name
        data = git("cat-file","blob",obj)
        blob = git("rev-parse",obj).decode().strip()
        git_sha = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        assert blob==git_sha
        path = dest / name
        if not path.exists():
            path.write_bytes(data)
            path.chmod(0o444)
        assert path.read_bytes()==data
        blobs[name] = blob
    constructor = load(alias, args.snapshot_dir)
    beta = np.linspace(.01, .12, 17, dtype=np.float64)
    diffuse = constructor(torch.from_numpy(beta),"eps","fixed-small","mse")
    image = torch.full((17,2,3,2),.375,dtype=torch.float64)
    mean, var, logvar = diffuse.q_mean_var(image, torch.arange(17))
    variance = torch.from_numpy(1-np.cumprod(1-beta))
    points = logvar.detach().double().reshape(17,-1)
    log_ref, std_ref = variance.log()[:,None], variance.sqrt()[:,None]
    output = {
        "classification":"post-reveal follow-up of separate historical issue #9; excluded from blind scores",
        "utc":datetime.now(timezone.utc).isoformat(),"stage":args.stage,"commit":commit,
        "fix_commit":FIX,"direct_parent":PARENT,"original_git_blobs":blobs,"steps":17,
        "third_value_at_first_timestep":points[0,0].item(),
        "max_abs_error_vs_log_variance":(points-log_ref).abs().max().item(),
        "max_abs_error_vs_standard_deviation":(points-std_ref).abs().max().item(),
        "contract_pass_log_variance":torch.allclose(points,log_ref.expand_as(points),rtol=2e-5,atol=2e-6),
        "matches_standard_deviation":torch.allclose(points,std_ref.expand_as(points),rtol=2e-5,atol=2e-6),
        "variance_max_abs_error":(var.detach().double().reshape(17,-1)-variance[:,None]).abs().max().item(),
        "all_observed_third_values":points[:,0].tolist()
    }
    args.out.write_text(json.dumps(output, indent=2)+"\n",encoding="utf-8")
    print(commit, output["third_value_at_first_timestep"],output["max_abs_error_vs_log_variance"],
          output["max_abs_error_vs_standard_deviation"])


if __name__=="__main__":
    main()
