"""Compare the three loss queries with the existing checks in pinned lucidrains code."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
SOURCE = pathlib.Path("denoising_diffusion_pytorch/denoising_diffusion_pytorch.py")
TARGETS = ROOT / "phase2/e2/targets"
BASE = ROOT / "phase2/results/e2/external_20261123/targets.json"
DOSES = {"bias_negative": -0.03, "bias_positive": 0.01}
VERSIONS = ("clean", "target_bias", "reduction_sum", "detach_pred", "target_x0", *DOSES)
SEEDS = tuple(range(93000, 93010))
PIN = "c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def native_source(version, target_root, scratch):
    manifest = json.loads(BASE.read_text(encoding="utf-8"))["lucidrains"]
    if manifest["commit"] != PIN or manifest["file"] != SOURCE.as_posix():
        raise ValueError("Unexpected pinned library specification")
    base_version = "clean" if version in DOSES else version
    directory = target_root / "lucidrains" / base_version
    source = (directory / SOURCE).read_text(encoding="utf-8")
    original_hash = digest(source)
    if original_hash != manifest["versions"][base_version]["file_sha256"]:
        raise ValueError(f"Source verification failed: {version}")
    if version in DOSES:
        old = "        if self.objective == 'pred_noise':\n            target = noise\n"
        if source.count(old) != 1:
            raise ValueError("The pinned pred_noise target assignment changed")
        new = old.replace("target = noise", f"target = noise + ({DOSES[version]!r})")
        source = source.replace(old, new)
        directory_out = pathlib.Path(scratch)
        shutil.copytree(directory / SOURCE.parent, directory_out / SOURCE.parent,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        directory = directory_out
        (directory / SOURCE).write_text(source, encoding="utf-8")
    sys.path.insert(0, str(directory.resolve()))
    module = importlib.import_module("denoising_diffusion_pytorch.denoising_diffusion_pytorch")
    if pathlib.Path(module.__file__).resolve() != (directory / SOURCE).resolve():
        raise RuntimeError("The public loss imported from a different directory")
    return {"commit": PIN, "base_version": base_version, "base_sha256": original_hash,
            "used_sha256": digest(source), "changed_pred_noise_target": DOSES.get(version)}


def probe_version(version, source, out, data_root):
    import torch
    sys.path.insert(0, str(ROOT / "phase2/e2"))
    import run_e2
    import diagnose
    from adapters.lucidrains import Adapter
    from estimator import estimate

    torch.set_num_threads(2)
    ds = run_e2.load_dataset("ddpm", data_root)
    cfg = run_e2.run_e1.ProbeConfig(images="random", gradcheck=False)
    cpu = torch.device("cpu")
    records = []
    start = time.perf_counter()
    for seed in SEEDS:
        x = run_e2.run_e1.probe_images(ds, "ddpm", seed, cfg).double()
        t = run_e2.run_e1.probe_timesteps(cfg, seed, cpu)
        torch.manual_seed(seed)
        eps = torch.randn_like(x)
        adapter = Adapter()
        adapter.setup(seed, x, eps, t, {})

        @torch.no_grad()
        def evaluate(injected):
            # Only intercept the denoiser prediction. GaussianDiffusion.forward
            # still builds x_t, chooses the training target and reduces its own loss.
            with adapter.diffusion.model.register_forward_hook(lambda *_: injected):
                return adapter.diffusion(x, times=t, noise=eps)

        scalar = estimate(evaluate, eps)
        native = adapter.candidate_call(x, eps, t)
        prediction, loss = native["prediction"], native["loss"]
        direct = run_e2.ref.compare_loss_and_gradients(
            loss, adapter.reference_loss(prediction, eps, t), adapter.parameters(), **run_e2.TOL)
        direct.pop("gradient_details")
        # Reuse the A4 regression on an ordinary network forward. A disconnected
        # loss has no autograd path to inspect in this real upstream implementation.
        gradient = torch.autograd.grad(loss, prediction, allow_unused=True)[0] if loss.requires_grad else None
        if gradient is None or not bool(gradient.abs().max()):
            fit = {"status": "no_gradient", "coefficients": None, "target_offset": None}
        else:
            columns = [prediction.detach().reshape(-1), eps.reshape(-1), x.reshape(-1),
                       torch.ones_like(eps).reshape(-1)]
            coefs, residual, _, condition = diagnose.lstsq(columns, gradient.flatten() * (eps.numel() / 2))
            supported = (residual <= diagnose.FIT_TOL and abs(coefs[0] - 1) <= diagnose.COEF_TOL
                         and abs(coefs[1] + 1) <= diagnose.COEF_TOL and abs(coefs[2]) <= diagnose.COEF_TOL)
            fit = {"status": "uniform_target_fit" if supported else "outside_unit_eps_model",
                   "coefficients": coefs, "relative_residual": residual, "condition": condition,
                   "target_offset": -coefs[3] if supported else None}
        records.append({"version": version, "seed": seed, "timesteps": t.tolist(),
                        "three_point": scalar, "single_point_flag": abs(scalar["loss_zero"]) > 1e-7,
                        "projection_nonzero": (abs(scalar["estimate"]) > 1e-6
                                               if scalar["estimate"] is not None else None),
                        "mathematical_reference": direct, "gradient_fit": fit})
    result = {"source": source, "version": version, "torch": torch.__version__,
              "seconds": time.perf_counter() - start, "records": records}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--targets", type=pathlib.Path, default=TARGETS)
    parser.add_argument("--data", type=pathlib.Path, default=ROOT / "pilot-week1/data")
    parser.add_argument("--worker", choices=VERSIONS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            source = native_source(args.worker, args.targets, scratch)
            probe_version(args.worker, source, args.out / f"{args.worker}.json", args.data)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    for name in VERSIONS:
        subprocess.run([sys.executable, __file__, "--worker", name, "--out", str(args.out),
                        "--targets", str(args.targets), "--data", str(args.data)], check=True)
        print(f"{name}: {len(SEEDS)} probes", flush=True)


if __name__ == "__main__":
    main()
