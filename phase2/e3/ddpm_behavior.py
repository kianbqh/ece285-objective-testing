"""E3-D: paired training of a small DDPM with the correct loss and each catalog DDPM error (GPU).

    python phase2/e3/ddpm_behavior.py --run-id e3d_pilot --pilot          # time a short run first
    python phase2/e3/ddpm_behavior.py --run-id e3d_01                     # everything; resumable
    python phase2/e3/ddpm_behavior.py --run-id e3d_01 --only canonical target_x0 --seeds 17   # a subset

The E3 counterpart for the diffusion family. The model is a small U-Net written here (the catalog's DDPMs are
probe networks too small to sample from), trained on MNIST (28 x 28, scaled to [-1, 1]) with the catalog's own
loss code (`ddpm_models.objective_from_prediction`) and schedule (linear, 1,000 steps). Versions share the
initial parameters, minibatch order, noise and timesteps for each seed. After training, 10,000 samples are
drawn from the EMA model with 100-step DDIM and scored with the small-classifier FID of A6.

Versions: canonical, target_x0, reduction_sum, target_bias, detach_pred, plus side arms that explain them:
sgd/canonical and sgd/reduction_sum (does the optimizer hide a loss-scale error?) and bias_0.01 / bias_0.03
(dose response of target_bias). Each finished run is appended to runs.jsonl, so an interrupted job resumes.

Several jobs can share one run ID (for example GPU pods launched under two course workspaces): before each run a
job claims it with a file in claims/ (created exclusively) and re-reads runs.jsonl, so no run is trained twice.
A claim older than CLAIM_STALE seconds whose run never finished (a killed job) is taken over.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import socket
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "pilot-week1"), str(HERE), str(ROOT / "phase2" / "followup")]

import ddpm_models as ddpm  # noqa: E402
import run_e3  # noqa: E402

CONFIG = {"steps": 10000, "batch": 128, "lr": 2e-4, "sgd_lr": 1e-2, "sgd_momentum": 0.9, "ema": 0.999,
          "eval_every": 500, "eval_images": 1000, "samples": 10000, "ddim_steps": 100, "seeds": [17, 29, 43],
          "channels": [32, 64, 128]}
CLAIM_STALE = 90 * 60  # one run takes well under this on a 1080 Ti
VERSIONS = ["canonical", "target_x0", "reduction_sum", "target_bias", "detach_pred",
            "sgd/canonical", "sgd/reduction_sum", "bias_0.01", "bias_0.03"]


# ---------------------------------------------------------------------------------------------------------
# Model


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], 1)


class Block(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.t = nn.Linear(t_dim, c_out)
        self.n2, self.c2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x))) + self.t(te)[:, :, None, None]
        return self.c2(F.silu(self.n2(h))) + self.skip(x)


class UNet(nn.Module):
    """28 -> 14 -> 7 and back; about 1.4M parameters with channels (32, 64, 128)."""

    def __init__(self, ch=(32, 64, 128), t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inp = nn.Conv2d(1, ch[0], 3, padding=1)
        self.d1, self.d2, self.d3 = Block(ch[0], ch[0], t_dim), Block(ch[0], ch[1], t_dim), Block(ch[1], ch[2], t_dim)
        self.down1, self.down2 = nn.Conv2d(ch[0], ch[0], 3, 2, 1), nn.Conv2d(ch[1], ch[1], 3, 2, 1)
        self.mid = Block(ch[2], ch[2], t_dim)
        self.u2, self.u1 = Block(ch[2] + ch[1], ch[1], t_dim), Block(ch[1] + ch[0], ch[0], t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], 1, 3, padding=1))

    def forward(self, x, t):
        te = self.t_mlp(timestep_embedding(t, self.t_dim))
        h1 = self.d1(self.inp(x), te)                       # 28
        h2 = self.d2(self.down1(h1), te)                    # 14
        h3 = self.mid(self.d3(self.down2(h2), te), te)      # 7
        u = F.interpolate(h3, scale_factor=2, mode="nearest")
        u = self.u2(torch.cat([u, h2], 1), te)              # 14
        u = F.interpolate(u, scale_factor=2, mode="nearest")
        return self.out(self.u1(torch.cat([u, h1], 1), te))  # 28


# ---------------------------------------------------------------------------------------------------------
# Losses


def arm(version):
    """(optimizer, catalog case, target bias for the dose arms)."""
    opt = "sgd" if version.startswith("sgd/") else "adam"
    name = version.split("/", 1)[1] if "/" in version else version
    if name.startswith("bias_"):
        return opt, "bias_dose", float(name[len("bias_"):])
    return opt, name, None


def own_loss(case, bias, pred, x0, noise, t):
    if case == "bias_dose":
        return (pred - (noise + bias)).square().flatten(1).mean(1).mean()
    return ddpm.objective_from_prediction(pred, x0, noise, t, case)


def declared_loss(pred, noise):
    return (pred - noise).square().flatten(1).mean(1).mean()


# ---------------------------------------------------------------------------------------------------------
# Training, sampling, scoring


def schedule_tensors(device):
    t = torch.arange(1000, device=device)
    a, s = ddpm.schedule(t, torch.float32, device)
    return a.reshape(-1), s.reshape(-1)


def train_one(version, seed, x_train, x_eval, device, steps, log):
    opt_name, case, bias = arm(version)
    torch.manual_seed(seed)
    model = UNet(tuple(CONFIG["channels"])).to(device)
    ema = UNet(tuple(CONFIG["channels"])).to(device)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    if opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=CONFIG["sgd_lr"], momentum=CONFIG["sgd_momentum"])
    a_all, s_all = schedule_tensors(device)
    gen = torch.Generator().manual_seed(seed)  # shared by every version of this seed
    eval_gen = torch.Generator().manual_seed(4242)
    e_noise = torch.randn(x_eval.shape, generator=eval_gen).to(device)
    e_t = torch.randint(0, 1000, (len(x_eval),), generator=eval_gen).to(device)
    xe = x_eval.to(device)
    trace = {"own_loss": [], "declared_loss": []}
    history, failure, n = [], None, len(x_train)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(n, (CONFIG["batch"],), generator=gen)
        noise = torch.randn((CONFIG["batch"], 1, 28, 28), generator=gen).to(device)
        t = torch.randint(0, 1000, (CONFIG["batch"],), generator=gen).to(device)
        x0 = x_train[idx].to(device)
        xt = a_all[t].view(-1, 1, 1, 1) * x0 + s_all[t].view(-1, 1, 1, 1) * noise
        pred = model(xt, t)
        loss = own_loss(case, bias, pred, x0, noise, t)
        opt.zero_grad(set_to_none=True)
        try:
            loss.backward()
        except RuntimeError as exc:  # loud failure, e.g. a detached prediction
            failure = {"step": step, "error": repr(exc)}
            break
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(CONFIG["ema"]).add_(pm.detach(), alpha=1 - CONFIG["ema"])
            trace["own_loss"].append(float(loss))
            trace["declared_loss"].append(float(declared_loss(pred, noise)))
        if not math.isfinite(trace["own_loss"][-1]):
            failure = {"step": step, "error": "non-finite loss"}
            break
        if step % CONFIG["eval_every"] == 0 or step == steps:
            with torch.no_grad():
                xte = a_all[e_t].view(-1, 1, 1, 1) * xe + s_all[e_t].view(-1, 1, 1, 1) * e_noise
                val = float(declared_loss(ema(xte, e_t), e_noise))
            history.append({"step": step, "val_declared_ema": val, "seconds": time.perf_counter() - start})
            log(f"{version:18s} seed {seed} step {step:6d} own {trace['own_loss'][-1]:.4g} "
                f"declared {trace['declared_loss'][-1]:.4f} val(EMA) {val:.4f} {time.perf_counter() - start:.0f}s")
    return ema, {"trace": trace, "history": history, "failure": failure,
                 "train_seconds": time.perf_counter() - start, "steps_completed": len(trace["own_loss"])}


@torch.no_grad()
def ddim_sample(model, n, device, seed, steps):
    a_all, s_all = schedule_tensors(device)
    ts = torch.linspace(999, 0, steps, device=device).round().long()
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, n, 1000):
        x = torch.randn((min(1000, n - i), 1, 28, 28), generator=gen).to(device)
        for j, t in enumerate(ts):
            tt = t.expand(len(x))
            eps = model(x, tt)
            x0 = ((x - s_all[t] * eps) / a_all[t]).clamp(-1, 1)
            if j + 1 < len(ts):
                tn = ts[j + 1]
                x = a_all[tn] * x0 + s_all[tn] * eps
            else:
                x = x0
        out.append(((x + 1) / 2).clamp(0, 1).cpu())
    return torch.cat(out)


# ---------------------------------------------------------------------------------------------------------


def monitors(own):
    """Reference-free alarms on the run's own loss (as in E3), plus 'no progress' for a flat loss."""
    import summarize_e3
    own = np.asarray(own, dtype=np.float64)
    m = summarize_e3.reference_free(own) if len(own) else {"first_alarm": None}
    no_progress = None
    if len(own) >= 2000:
        first, at = own[:100].mean(), own[1900:2000].mean()
        no_progress = 2000 if at > 0.95 * first else None
    m["no_progress"] = no_progress
    fired = [v for k, v in m.items() if k != "first_alarm" and v]
    m["first_alarm"] = min(fired) if fired else None
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--pilot", action="store_true", help="canonical, one seed, 500 steps, 1,000 samples")
    ap.add_argument("--only", nargs="+", default=VERSIONS)
    ap.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    ap.add_argument("--steps", type=int, default=CONFIG["steps"])
    ap.add_argument("--samples", type=int, default=CONFIG["samples"], help="samples drawn for the FID")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-root", type=pathlib.Path, default=ROOT / "pilot-week1" / "data")
    ap.add_argument("--out-root", type=pathlib.Path, default=ROOT / "phase2" / "results" / "e3d")
    args = ap.parse_args(argv)
    device = run_e3.select_device(args.device if args.device != "auto" else "auto")
    CONFIG["samples"] = args.samples
    if args.pilot:
        args.only, args.seeds, args.steps = ["canonical"], args.seeds[:1], 500
        CONFIG["samples"] = 1000
    out = args.out_root / args.run_id
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    log_file = (out / "train.log").open("a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    import gmm_fid
    from torchvision.datasets import MNIST
    from torchvision.utils import save_image
    train = MNIST(str(args.data_root), train=True, download=False)
    test = MNIST(str(args.data_root), train=False, download=False)
    x_all01, y_all = train.data.unsqueeze(1).float() / 255.0, train.targets
    x_test01 = test.data.unsqueeze(1).float() / 255.0
    train_ids, val_ids = run_e3.split_ids(len(x_all01))
    x_train = x_all01[train_ids] * 2 - 1
    x_eval = x_all01[val_ids][:CONFIG["eval_images"]] * 2 - 1
    clf_path = out / "classifier.pt"
    clf = gmm_fid.Classifier()
    if clf_path.exists():
        clf.load_state_dict(torch.load(clf_path))
        clf.eval()
    else:
        clf, _ = gmm_fid.train_classifier(x_all01[train_ids], y_all[train_ids], x_all01[val_ids], y_all[val_ids], log)
        torch.save(clf.state_dict(), clf_path.with_suffix(f".{os.getpid()}.tmp"))
        os.replace(clf_path.with_suffix(f".{os.getpid()}.tmp"), clf_path)  # another job may load it
    real = gmm_fid.stats(gmm_fid.features(clf, x_test01))
    manifest = {"config": CONFIG, "args": {k: str(v) for k, v in vars(args).items()}, "device": str(device),
                "device_name": run_e3.device_name(device), "torch": torch.__version__,
                "parameters": sum(p.numel() for p in UNet(tuple(CONFIG["channels"])).parameters())}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    runs_path = out / "runs.jsonl"
    claims = out / "claims"
    claims.mkdir(exist_ok=True)

    def finished():
        if not runs_path.exists():
            return set()
        return {(r["version"], r["seed"]) for r in map(json.loads, filter(str.strip, runs_path.read_text().splitlines()))}

    def claim(tag):
        path = claims / tag
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                return claim(tag)
            if age < CLAIM_STALE:
                return False
            log(f"taking over stale claim {tag} ({age / 60:.0f} min old)")
            path.unlink(missing_ok=True)
            return claim(tag)
        os.write(fd, f"{socket.gethostname()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
        os.close(fd)
        return True

    done = finished()
    log(f"E3-D {args.run_id}: {len(args.only)} versions x {len(args.seeds)} seeds x {args.steps} steps on "
        f"{run_e3.device_name(device)}; {manifest['parameters']} parameters; {len(done)} runs already done")
    for seed in args.seeds:
        for version in args.only:
            tag = f"{version.replace('/', '-')}_seed{seed}"
            if (version, seed) in finished() or not claim(tag):
                continue
            if (version, seed) in finished():  # finished by another job between the two checks
                continue
            log(f"START {version} seed {seed} on {socket.gethostname()}")
            try:
                ema, rec = train_one(version, seed, x_train, x_eval, device, args.steps, log)
            except BaseException:
                (claims / tag).unlink(missing_ok=True)
                raise
            trace = rec.pop("trace")
            np.savez_compressed(out / "traces" / f"{tag}.npz", **{k: np.asarray(v, dtype=np.float64)
                                                                  for k, v in trace.items()})
            start = time.perf_counter()
            if rec["steps_completed"] > 0:
                samples = ddim_sample(ema, CONFIG["samples"], device, 5050, CONFIG["ddim_steps"])
                finite = bool(torch.isfinite(samples).all())
                samples = torch.nan_to_num(samples, nan=0.5)
                save_image(samples[:64], out / "images" / f"{tag}.png", nrow=8)
                feats = gmm_fid.features(clf, samples)
                try:
                    rec["fid"] = gmm_fid.fid(gmm_fid.stats(feats), real) if finite and np.isfinite(feats).all() else None
                except np.linalg.LinAlgError:
                    rec["fid"] = None
                rec["samples_finite"] = finite
                rec["sample_mean"] = float(samples.mean())
            else:
                rec["fid"], rec["sample_mean"] = None, None
            rec["sample_seconds"] = time.perf_counter() - start
            rec.update({"version": version, "seed": seed, "monitors": monitors(trace["own_loss"])})
            torch.save(ema.state_dict(), out / "traces" / f"{tag}_ema.pt")
            with runs_path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            log(f"DONE {version} seed {seed}: FID {rec['fid']} failure {rec['failure']} "
                f"({rec['train_seconds']:.0f}s train, {rec['sample_seconds']:.0f}s sampling)")
    if args.pilot and runs_path.exists():
        r = json.loads(runs_path.read_text().splitlines()[-1])
        per_step = r["train_seconds"] / max(1, r["steps_completed"])
        est = per_step * CONFIG["steps"] * len(VERSIONS) * len(CONFIG["seeds"]) / 3600
        log(f"PILOT: {per_step * 1000:.1f} ms/step; full grid ({len(VERSIONS)} x {len(CONFIG['seeds'])} x "
            f"{CONFIG['steps']} steps) about {est:.1f} h of training plus sampling")
    log_file.close()


if __name__ == "__main__":
    main()
