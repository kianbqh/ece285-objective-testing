"""Blind native-network probe, CPU float32; compare to independently derived DDPM math."""

import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import torch
import blind_ref


def measure(a, b):
    a, b = a.detach().double(), b.detach().double()
    error = (a - b).abs()
    primary = error <= (2e-6 + 2e-5 * b.abs())
    strict = error <= (1e-10 + 1e-10 * b.abs())
    return {"max_absolute_error": error.max().item(), "elements": error.numel(),
            "primary_violations": (~primary).sum().item(), "strict_violations": (~strict).sum().item()}


def compare(model, diffusion, betas, x0, eps, t):
    observed = {}

    def record(module, args, prediction):
        observed["xt"] = args[0].detach()
        observed["time"] = args[1].detach()
        observed["prediction"] = prediction.detach()

    handle = model.register_forward_hook(record)
    try:
        per_example = diffusion.training_losses(model, x0, t, noise=eps)["loss"]
    finally:
        handle.remove()
    names, params = zip(*model.named_parameters())
    native_grads = torch.autograd.grad(per_example.mean(), params, allow_unused=True)
    xt, _, _ = blind_ref.terms(betas, x0, t, eps)
    reference_prediction = model(xt.float(), t)
    reference_loss = blind_ref.loss(reference_prediction, eps)
    expected_grads = torch.autograd.grad(reference_loss.mean(), params, allow_unused=True)
    gradients = {}
    for name, got, expected in zip(names, native_grads, expected_grads):
        if got is not None and expected is not None:
            gradients[name] = measure(got, expected)
        else:
            gradients[name] = {"native_connected": got is not None, "reference_connected": expected is not None}
    measured = [g for g in gradients.values() if "elements" in g]
    gradient_summary = {
        "parameter_tensors": len(names),
        "connected_in_both": len(measured),
        "native_nonzero_tensors": sum(g is not None and bool(torch.count_nonzero(g)) for g in native_grads),
        "max_absolute_error": max(g["max_absolute_error"] for g in measured),
        "primary_violations": sum(g["primary_violations"] for g in measured),
        "strict_violations": sum(g["strict_violations"] for g in measured),
        "compared_elements": sum(g["elements"] for g in measured),
        "exceptions": {k: v for k, v in gradients.items() if "elements" not in v or v["primary_violations"]},
    }
    return {
        "native_losses": per_example.detach().tolist(), "reference_losses": reference_loss.detach().tolist(),
        "xt": measure(observed["xt"], xt), "t_match": torch.equal(observed["time"], t),
        "prediction": measure(observed["prediction"], reference_prediction), "native_prediction_max_abs": observed["prediction"].abs().max().item(),
        "per_example_loss": measure(per_example, reference_loss), "gradients": gradient_summary,
    }, native_grads


def run(upstream, record):
    record["phase"] = "verify_checkout"
    def git(*args):
        return subprocess.check_output(["git", "-C", str(upstream), *args], text=True).strip()
    record["commit"] = git("rev-parse", "HEAD")
    if record["commit"] != "1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5" or git("diff", "HEAD", "--name-only"):
        raise ValueError("Unexpected checkout")
    sys.path.insert(0, str(upstream))
    record["phase"] = "import_public_interfaces"
    from improved_diffusion import gaussian_diffusion as gd
    from improved_diffusion.unet import UNetModel

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = 104729
    torch.manual_seed(seed)
    betas = np.linspace(0.0005, 0.02, 100, dtype=np.float64)
    record["phase"] = "construct"
    diffusion = gd.GaussianDiffusion(betas=betas, model_mean_type=gd.ModelMeanType.EPSILON,
        model_var_type=gd.ModelVarType.FIXED_SMALL, loss_type=gd.LossType.MSE, rescale_timesteps=False)
    config = dict(in_channels=1, model_channels=32, out_channels=1, num_res_blocks=1,
                  attention_resolutions=(), dropout=0., channel_mult=(1,2))
    model = UNetModel(**config).cpu().float().train()
    gen = torch.Generator().manual_seed(seed)
    shape = (2,1,8,8)
    x0 = torch.rand(shape, generator=gen)*2-1
    eps = torch.randn(shape, generator=gen)
    t = torch.tensor([7,83])
    lr = 0.001
    record.update({"seed": seed, "t": t.tolist(), "shape": shape, "native_model": config,
                   "parameters": sum(p.numel() for p in model.parameters()), "optimizer": "SGD",
                   "lr": lr, "torch": str(torch.__version__), "device": "CPU float32",
                   "reference": "independent float64 forward mixture, float32 native U-Net, float64 reference loss"})
    record["phase"] = "before_step"
    first, grads = compare(model, diffusion, betas, x0, eps, t)
    record["before"] = first
    replay, replay_grads = compare(model, diffusion, betas, x0, eps, t)
    record["pre_step_replay_equal"] = (replay == first and all(
        (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        for a, b in zip(grads, replay_grads)))
    record["phase"] = "single_optimizer_step"
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    diffusion.training_losses(model, x0, t, noise=eps)["loss"].mean().backward()
    opt.step()
    record["phase"] = "after_step"
    second, _ = compare(model, diffusion, betas, x0, eps, t)
    record["after"] = second
    record["mean_loss_change_on_same_batch"] = float(np.mean(second["native_losses"])-np.mean(first["native_losses"]))
    comparisons_pass = all(
        item["t_match"] and item["xt"]["primary_violations"] == 0
        and item["prediction"]["primary_violations"] == 0 and item["per_example_loss"]["primary_violations"] == 0
        and not item["gradients"]["exceptions"] and item["gradients"]["native_nonzero_tensors"] > 0
        for item in (first, second))
    record["outcome"] = "pass" if comparisons_pass and record["pre_step_replay_equal"] else "discrepancy"
    record["phase"] = "finished"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Choose a new result path.")
    result = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run(args.upstream.resolve(), result)
    except Exception as exc:
        result.update(outcome="unresolved", exception_type=type(exc).__name__)
        if isinstance(exc, ImportError):
            result["missing_module"] = exc.name
    result["saved_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k: result.get(k) for k in ("outcome", "phase", "exception_type", "missing_module")}))
    sys.exit(0 if result["outcome"]=="pass" else 1)
