"""Paired interventions on archived MNIST DDPMs, using the original E3 sampler and scorer."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.datasets import MNIST
from torchvision.utils import make_grid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "phase2/e3"))
import ddpm_behavior as e3
import gmm_fid

ARCHIVE = ROOT / "phase2/results/e3d/e3d_01"
DEFAULT_OUT = ROOT / "phase2/results/extensions/sampling"
SEEDS = (17, 29, 43)
DOSES = ("0.01", "0.03")
NOISE_SEED = 5050
N_SAMPLES = 10000
N_STEPS = 100


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def dump(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def weights(version, seed):
    return ARCHIVE / "traces" / f"{version}_seed{seed}_ema.pt"


def load_model(version, seed, device):
    net = e3.UNet(tuple(e3.CONFIG["channels"])).to(device)
    net.load_state_dict(torch.load(weights(version, seed), map_location=device, weights_only=True))
    return net.eval()


def representation(out, x):
    # Store the first sixteen fixed-noise images without an independent contrast stretch.
    img = make_grid(x[:16], nrow=8, padding=1, pad_value=0).mul(255).round().byte()
    Image.fromarray(img[0].numpy(), mode="L").save(out)


def brightness_match(x, desired_mean):
    # Find one scalar for the full generated set, saturating pixels to the image range.
    lo, hi = -1.0, 1.0
    for _ in range(32):
        mid = (lo + hi) / 2.0
        achieved = float((x + mid).clamp(0, 1).mean(dtype=torch.float64))
        if achieved < desired_mean:
            lo = mid
        else:
            hi = mid
    shift = (lo + hi) / 2.0
    return (x + shift).clamp(0, 1), shift


class Experiment:
    def __init__(self, out, device, data_path):
        self.out, self.device, self.data_path = out, device, data_path
        for sub in ("rows", "images", "teacher"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        self.classifier = gmm_fid.Classifier().eval()
        self.classifier.load_state_dict(torch.load(ARCHIVE / "classifier.pt", weights_only=True))
        real = MNIST(data_path, train=False, download=False).data.unsqueeze(1).float().div(255)
        self.real_stats = gmm_fid.stats(gmm_fid.features(self.classifier, real))
        files = [ARCHIVE / "classifier.pt", Path(e3.__file__), Path(e3.ddpm.__file__),
                 Path(gmm_fid.__file__), Path(__file__)]
        files += [weights(v, s) for s in SEEDS for v in ("canonical", "bias_0.01", "bias_0.03")]
        manifest = dict(seeds=SEEDS, doses=DOSES, sampling_seed=NOISE_SEED, samples=N_SAMPLES,
                        steps=N_STEPS, torch=str(torch.__version__), device=str(device),
                        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                        scoring="MNIST classifier FD, 128 features, all 10000 MNIST test images",
                        real_images_sha256=tensor_sha(real),
                        files={p.relative_to(ROOT).as_posix(): sha(p) for p in files})
        self.signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        manifest_path = out / "manifest.json"
        if manifest_path.exists() and read(manifest_path)["signature"] != self.signature:
            raise ValueError(f"{out} has a different environment, source, assets or design. Choose a fresh directory.")
        dump(manifest_path, dict(signature=self.signature, **manifest))

    def key(self, seed, arm, dose):
        return f"s{seed}_{arm}" if dose is None else f"s{seed}_{dose}_{arm}"

    def row_path(self, key):
        return self.out / "rows" / f"{key}.json"

    def done(self, key, shift, evidence=None):
        path = self.row_path(key)
        if not path.exists():
            return False
        row = read(path)
        if (row["signature"], row["prediction_shift"], row.get("estimate_sha256")) != (self.signature, shift, evidence):
            raise ValueError(f"Existing {key} has different inputs. Use a fresh output directory.")
        return (self.out / "images" / f"{key}.png").is_file()

    def score(self, samples, seed, arm, dose, version, shift, sampling_secs, **extras):
        started = time.perf_counter()
        if not torch.isfinite(samples).all():
            raise ValueError(f"Nonfinite samples in {seed} {arm} {dose}.")
        f = gmm_fid.features(self.classifier, samples)
        fd = gmm_fid.fid(gmm_fid.stats(f), self.real_stats)
        key = self.key(seed, arm, dose)
        png = self.out / "images" / f"{key}.png"
        representation(png, samples)
        row = dict(signature=self.signature, seed=seed, dose=dose, arm=arm, checkpoint=version,
                   prediction_shift=shift, samples=len(samples), feature_fd=float(fd),
                   pixel_mean=float(samples.mean(dtype=torch.float64)),
                   images_sha256=sha(png), first64_float_sha256=tensor_sha(samples[:64]),
                   sampling_seconds=sampling_secs, scoring_seconds=time.perf_counter()-started, **extras)
        dump(self.row_path(key), row)
        print(f"{key:<30s} FD {fd:8.3f}    mean {row['pixel_mean']:.5f}", flush=True)

    def sample(self, seed, arm, dose, shift, estimate_sha=None):
        key = self.key(seed, arm, dose)
        brightness_key = self.key(seed, "post_brightness", dose)
        if self.done(key, shift, estimate_sha):
            if arm != "biased" or self.done(brightness_key, 0.0):
                return
        version = "canonical" if arm in ("clean", "clean_plus") else f"bias_{dose}"
        model = load_model(version, seed, self.device)
        started = time.perf_counter()
        predictor = model if shift == 0 else lambda xt, t: model(xt, t) + shift
        images = e3.ddim_sample(predictor, N_SAMPLES, self.device, NOISE_SEED, N_STEPS)
        secs = time.perf_counter() - started
        if arm == "biased":
            ref = read(self.row_path(self.key(seed, "clean", None)))["pixel_mean"]
            begin = time.perf_counter()
            fixed, delta = brightness_match(images, ref)
            self.score(fixed, seed, "post_brightness", dose, version, 0.0, 0.0,
                       pixel_shift=delta, target_pixel_mean=ref, adjustment_seconds=time.perf_counter()-begin)
        self.score(images, seed, arm, dose, version, shift, secs, estimate_sha256=estimate_sha)

    def teacher(self, seed, dose):
        dest = self.out / "teacher" / f"s{seed}_{dose}.json"
        if dest.exists():
            if read(dest)["signature"] != self.signature:
                raise ValueError("Teacher probe signature mismatch.")
            return
        images = MNIST(self.data_path, train=True, download=False).data
        _, val_ids = e3.run_e3.split_ids(len(images))
        ids = val_ids[1000:2000]
        x = images[ids].unsqueeze(1).float().div(127.5).sub(1)
        noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(79231))
        clean = load_model("canonical", seed, self.device)
        biased = load_model(f"bias_{dose}", seed, self.device)
        a, s = e3.schedule_tensors(self.device)
        rows = []
        for t in (50, 500, 950):
            chunks = []
            for start in range(0, len(x), 100):
                xx = x[start:start+100].to(self.device)
                eps = noise[start:start+100].to(self.device)
                xt = a[t]*xx + s[t]*eps
                times = torch.full((len(xx),), t, device=self.device)
                chunks.append((biased(xt, times)-clean(xt, times)).cpu())
            diff = torch.cat(chunks).double()
            rows.append(dict(t=t, mean_difference=float(diff.mean()),
                             rmse_after_known_correction=float((diff-float(dose)).square().mean().sqrt()),
                             rmse_after_demeaning=float(diff.std(unbiased=False))))
        dump(dest, dict(signature=self.signature, seed=seed, dose=dose, observations=rows,
                        n=len(x), split="validation positions [1000,2000)", noise_seed=79231,
                        indices_sha256=tensor_sha(torch.as_tensor(ids)), noise_sha256=tensor_sha(noise)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["known", "diagnosed", "teacher"], required=True)
    parser.add_argument("--estimates", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT/"pilot-week1/data")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    experiment = Experiment(args.out, torch.device(args.device), args.data_root)
    if args.stage == "diagnosed":
        if not args.estimates:
            parser.error("--estimates is required for diagnosed sampling")
        estimates = read(args.estimates)["sampling_estimates"]
        evidence = sha(args.estimates)
        if set(estimates) != set(DOSES) or not all(np.isfinite(float(v)) for v in estimates.values()):
            raise ValueError("Expected one finite estimate for each declared dose.")
    with torch.inference_mode():
        for dose in DOSES:
            for seed in SEEDS:
                if args.stage == "known":
                    experiment.sample(seed, "clean", None, 0.0)
                    experiment.sample(seed, "clean_plus", dose, float(dose))
                    experiment.sample(seed, "biased", dose, 0.0)
                    experiment.sample(seed, "known_minus", dose, -float(dose))
                elif args.stage == "diagnosed":
                    experiment.sample(seed, "diagnosed_minus", dose, -float(estimates[dose]), evidence)
                else:
                    experiment.teacher(seed, dose)


if __name__ == "__main__":
    main()
