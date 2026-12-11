"""Paired GPU runs using the two original loss and sample implementations."""
import argparse
import contextlib
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torchvision.datasets import MNIST
from torchvision.utils import save_image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATA = PROJECT / "pilot-week1/data"
STORE = PROJECT / ".local/silent-ddpm-20261211/runs"
sys.path.insert(0, str(PROJECT / "phase2/e3"))
import ddpm_behavior
import run_e3
from mnist_scoring import MNISTScorer
from paired_metrics import loss_summary
from target_api import load

STEPS = 2000
TIMES = 64
BATCH = 64


class CourseDenoiser(ddpm_behavior.UNet):
    channels = 1
    out_dim = 1
    self_condition = False
    random_or_learned_sinusoidal_cond = False

    def forward(self, x, time_index, x_self_cond=None):
        return super().forward(x, time_index)


def checksum_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def validation(net, images, objective, device):
    generator = torch.Generator().manual_seed(715813)
    n = len(images)
    eps = torch.randn(images.shape, generator=generator).to(device)
    t = torch.randint(TIMES, (n,), generator=generator).to(device)
    # Conventional cosine schedule discretized independently of either implementation.
    grid = torch.arange(TIMES+1, dtype=torch.float64) / TIMES
    base = torch.cos((grid+.008)/1.008*(np.pi/2)).square()
    betas = (1-base[1:]/base[:-1]).clamp(0,.999)
    ab = (1-betas).cumprod(0).to(device=device,dtype=torch.float32)[t].view(-1,1,1,1)
    x = images.to(device).float().div(127.5).sub(1)
    noisy = ab.sqrt()*x + (1-ab).sqrt()*eps
    reference = eps if objective=="pred_noise" else ab.sqrt()*eps-(1-ab).sqrt()*x
    with torch.inference_mode():
        predictions = torch.cat([net(noisy[i:i+BATCH], t[i:i+BATCH]) for i in range(0,n,BATCH)])
    return float((predictions-reference).square().mean())


def run(label, seed, objective, min_snr, smoke=False):
    cls = load(label)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Prepared paired run requires the course CUDA Python")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    z = "smoke" if smoke else f"{label}-{seed}"
    if smoke:
        z += "-"+label
    results = (STORE if smoke else HERE / "measurements") / z
    results.mkdir(parents=True, exist_ok=True)
    cache = STORE / z
    cache.mkdir(parents=True,exist_ok=True)
    if (results/"result.json").exists():
        old = json.loads((results/"result.json").read_text(encoding="utf-8"))
        if old["objective"]!=objective or old["min_snr"]!=min_snr: raise ValueError("different configuration")
        print("Archived",z,flush=True)
        return
    if (results/"progress.json").exists() and not smoke:
        previous=json.loads((results/"progress.json").read_text(encoding="utf-8"))
        atomic_json(results/f"prior-attempt-{time.time_ns()}.json",previous)
    steps = 3 if smoke else STEPS
    n_samples = 32 if smoke else 2048
    n_eval = 64 if smoke else 512
    net = CourseDenoiser((16,32,64),64).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).requires_grad_(False)
    options = dict(image_size=28,timesteps=TIMES,sampling_timesteps=24,beta_schedule="cosine",
                   objective=objective,min_snr_loss_weight=min_snr,min_snr_gamma=5.,
                   loss_type="l2",auto_normalize=True,ddim_sampling_eta=0.)
    diffusion = cls(net,**options).to(device)
    sampler = cls(ema,**options).to(device)
    state = torch.cat([p.detach().reshape(-1) for p in net.parameters()])
    init_sha=checksum_tensor(state)
    opt = torch.optim.Adam(net.parameters(),lr=.0004)
    corpus = MNIST(str(DATA),train=True,download=False).data.unsqueeze(1)
    tr, val = run_e3.split_ids(len(corpus))
    validation_data = corpus[val[:n_eval]].contiguous()
    train = corpus[tr].contiguous().to(device)
    data_rng = torch.Generator(device=device).manual_seed(seed+100000)
    noise_rng = torch.Generator(device=device).manual_seed(seed+200000)
    tensors, targets = list(ema.parameters()),list(net.parameters())
    raw_trace, validations = [], []
    stream_checks = {}
    begin=time.monotonic()
    with (results/"loss.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f);wr.writerow(["step","own_training_loss"])
        for step in range(1,steps+1):
            ids=torch.randint(len(train),(BATCH,),generator=data_rng,device=device)
            x=train[ids].float().div(127.5).sub(1)
            t=torch.randint(TIMES,(BATCH,),generator=noise_rng,device=device)
            eps=torch.randn(x.shape,device=device,generator=noise_rng)
            if step in (1,steps):
                stream_checks[str(step)] = [checksum_tensor(ids),checksum_tensor(t),checksum_tensor(eps)]
            own = diffusion.p_losses(x,t,noise=eps)
            opt.zero_grad(set_to_none=True)
            own.backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(tensors,targets,.005)
            number=float(own.detach())
            if not np.isfinite(number):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            raw_trace.append(number)
            wr.writerow([step,number])
            if step==1 or step%200==0 or step==steps:
                f.flush()
                validations.append({"step":step,"unweighted_validation_mse":validation(ema,validation_data,objective,device)})
                atomic_json(results/"progress.json",{"stage":"training","step":step,"elapsed":time.monotonic()-begin})
    train_seconds=time.monotonic()-begin
    if not smoke:
        torch.save(ema.state_dict(),cache/"ema.pt")
    ema.eval()
    torch.manual_seed(702041)
    torch.cuda.manual_seed_all(702041)
    sample_rng_start=checksum_tensor(torch.cuda.get_rng_state())
    atomic_json(results/"progress.json",{"stage":"sampling","step":steps,"elapsed":train_seconds})
    samples=[]
    with torch.inference_mode(), open(os.devnull,"w") as quiet, contextlib.redirect_stderr(quiet):
        for i in range(0,n_samples,128):
            samples.append(sampler.sample(batch_size=min(128,n_samples-i)).cpu())
    samples=torch.cat(samples)
    sample_rng_end=checksum_tensor(torch.cuda.get_rng_state())
    if not torch.isfinite(samples).all(): raise FloatingPointError("nonfinite generated samples")
    if samples.min() < -1e-6 or samples.max() > 1+1e-6: raise ValueError("sample scale")
    score=MNISTScorer().score(samples.clamp(0,1),"unit") if not smoke else {"feature_fd":None}
    if not smoke:
        torch.save(samples.clamp(0,1),cache/"samples_float32.pt")
    torch.save((samples.clamp(0,1)*255).round().byte(),cache/"samples_uint8.pt")
    save_image(samples[:32],results/"samples.png",nrow=8,padding=1)
    record={"label":label,"seed":seed,"objective":objective,"min_snr":min_snr,"steps":steps,
            "batch":BATCH,"initial_sha256":init_sha,"paired_stream_sha256":stream_checks,"train_seconds":train_seconds,
            "total_seconds":time.monotonic()-begin,"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
            "validation":validations,"score":score,"loss":loss_summary(raw_trace) if not smoke else raw_trace,
            "sampler":"upstream DDIM eta=0, 24 steps","sampling_seed":702041,"samples":n_samples,
            "sampling_rng_start_sha256":sample_rng_start,"sampling_rng_end_sha256":sample_rng_end}
    atomic_json(results/"result.json",record)
    atomic_json(results/"progress.json",{"stage":"complete","step":steps,"elapsed":record["total_seconds"]})
    print("Completed",z,steps,"updates",round(record["total_seconds"],1),"seconds",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--label",choices=["A","B"],required=True)
    parser.add_argument("--seed",type=int,nargs="+",required=True)
    parser.add_argument("--objective",choices=["pred_noise","pred_v"],required=True)
    parser.add_argument("--min-snr",choices=["on","off"],required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    try:
        for seed in args.seed:
            run(args.label,seed,args.objective,args.min_snr=="on",args.smoke)
    except Exception as exc:
        # Do not print traceback or implementation lines before unblinding.
        print("Run failed:",type(exc).__name__,str(exc).splitlines()[0][:260],flush=True)
        sys.exit(1)
