"""E3 (behavior): paired training of the correct beta-VAE objective and the four catalog errors.

Mid-term report, Section "Behavior experiment (E3)", widened from the KL-omitted error to every VAE error
in the catalog. MLPVAE A from pilot-week1, MNIST training data split into 55,000 train / 5,000 validation
images by split seed 285; the official test set is used once, after training. Versions: the declared
objective R + 0.7K ("canonical") and the errors beta_all, kl_omitted, kl_sign and detach_recon.
Seeds 17/29/43 are paired: every version of a seed shares initial parameters, minibatch order and
reparameterization noise. float32, Adam lr 1e-3, batch 64, 5,000 steps, no early stopping; the final step
is compared. A non-finite loss stops that run and is kept as a result.

--beta-sweep adds correct-objective arms R + beta*K ("sweep_b<beta>") so each error can be placed on the
rate-distortion curve of the correct loss. Every step's own training loss and minibatch R and K are saved
in traces/, which summarize_e3.py uses for the loss-curve monitors.

One evaluator, written here from the declared objective, scores every model: pixel-summed Bernoulli NLL R
(three fixed posterior draws), analytic KL K, R + K, R + 0.7K, active units, and the mean and spread of the
codes against N(0, I). Training losses of the two versions are never compared directly.

    python phase2/e3/run_e3.py --run-id e3_check_01 --steps 100 --seeds 17 --versions canonical
    python phase2/e3/run_e3.py --run-id e3_main_01 --beta-sweep
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
PILOT = ROOT / "pilot-week1"
sys.path.insert(0, str(PILOT))

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import vae_models as vae  # noqa: E402

CONFIG = {
    "model": "MLPVAE A", "implementation": "a", "beta": 0.7,
    "versions": ["canonical", "beta_all", "kl_omitted", "kl_sign", "detach_recon"],
    "beta_sweep": [0.0, 0.1, 0.3, 1.0, 2.0, 4.0],
    "seeds": [17, 29, 43], "split_seed": 285, "train_size": 55000, "val_size": 5000, "batch_size": 64,
    "lr": 1e-3, "steps": 5000, "eval_every": 500, "trend_val_images": 512, "posterior_draws": 3,
    "eval_noise_seed": 2026, "noise_seed_offset": 100000, "active_unit_threshold": 1e-2,
    "display_test_images": 32, "prior_samples": 64, "display_seed": 4040, "dtype": "float32",
}
VERSIONS = tuple(CONFIG["versions"])
SWEEP_PREFIX = "sweep_b"


def sweep_name(beta: float) -> str:
    return f"{SWEEP_PREFIX}{beta:g}"


def arm(version: str):
    """(loss case, training beta) of a version. Sweep arms train the correct loss at another beta."""
    if version.startswith(SWEEP_PREFIX):
        return "canonical", float(version[len(SWEEP_PREFIX):])
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}")
    return version, CONFIG["beta"]


# ---------------------------------------------------------------------------------------------------------
# Data


def load_mnist(data_root: pathlib.Path):
    """MNIST pixels in [0, 1] (the same values as ToTensor()), not binarized, as in the pilot."""
    from torchvision.datasets import MNIST

    train = MNIST(str(data_root), train=True, download=False)
    test = MNIST(str(data_root), train=False, download=False)
    to_x = lambda ds: ds.data.unsqueeze(1).float() / 255.0  # noqa: E731
    return to_x(train), to_x(test)


def split_ids(n_total: int = 60000):
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(CONFIG["split_seed"]))
    train, val = CONFIG["train_size"], CONFIG["val_size"]
    return perm[:train], perm[train:train + val]


# ---------------------------------------------------------------------------------------------------------
# Device


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(requested)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return device


def device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------------------------------------
# Evaluator (identical for every model)


def bernoulli_nll(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per-image pixel-summed Bernoulli NLL, the R term of the declared objective."""
    return -(x * F.logsigmoid(logits) + (1 - x) * F.logsigmoid(-logits)).flatten(1).sum(1)


@torch.no_grad()
def evaluate(model, x_all: torch.Tensor, device: torch.device, batch: int = 500) -> dict:
    """Declared-objective metrics and code statistics, as per-image means.

    The posterior noise comes from a generator reseeded on every call, so every model sees the same
    draws for the same image.
    """
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(CONFIG["eval_noise_seed"])
    r_sum = k_sum = 0.0
    mus, variances = [], []
    for start in range(0, len(x_all), batch):
        x = x_all[start:start + batch].to(device)
        r = torch.zeros(x.shape[0], device=device, dtype=torch.float64)
        for _ in range(CONFIG["posterior_draws"]):
            noise = torch.randn(x.shape[0], vae.LATENT_DIM, generator=gen).to(device)
            out = model(x, noise)
            r += bernoulli_nll(out["logits"], x).double()
        r /= CONFIG["posterior_draws"]
        mu, logvar = out["mu"].double(), out["logvar"].double()
        k = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1)
        r_sum += float(r.sum())
        k_sum += float(k.sum())
        mus.append(mu.cpu())
        variances.append(logvar.exp().cpu())
    model.train(was_training)

    n = len(x_all)
    R, K = r_sum / n, k_sum / n
    mu = torch.cat(mus)
    sigma2 = torch.cat(variances)
    mean_code = mu.mean(0)
    var_of_means = mu.var(0)  # Cov_x(E_q[z]) diagonal, used for active units (Burda et al.)
    # Aggregate posterior q(z) = mean_x q(z|x): per-dimension mean and variance (law of total variance).
    aggregate_var = var_of_means + sigma2.mean(0)
    # KL from a diagonal Gaussian with the aggregate posterior's moments to the prior N(0, I).
    aggregate_gauss_kl = 0.5 * float((mean_code.square() + aggregate_var - 1 - aggregate_var.log()).sum())
    return {
        "R": R, "K": K, "neg_elbo": R + K, "declared_objective": R + CONFIG["beta"] * K,
        "active_units": int((var_of_means > CONFIG["active_unit_threshold"]).sum()), "latent_dim": vae.LATENT_DIM,
        "code_mean_l2": float(mean_code.norm()),
        "code_var_of_means_min": float(var_of_means.min()), "code_var_of_means_max": float(var_of_means.max()),
        "posterior_std_mean": float(sigma2.sqrt().mean()),
        "aggregate_var_min": float(aggregate_var.min()), "aggregate_var_mean": float(aggregate_var.mean()),
        "aggregate_var_max": float(aggregate_var.max()), "aggregate_gauss_kl_to_prior": aggregate_gauss_kl,
        "images": n,
    }


# ---------------------------------------------------------------------------------------------------------
# Training


def decode_latent(model, z: torch.Tensor) -> torch.Tensor:
    """Decoder logits for latent codes z, for either catalog implementation."""
    if isinstance(model, vae.MLPVAE):
        return model.decoder(z)
    return model.image_decoder(model.latent_projection(z).reshape(z.shape[0], 16, 7, 7))


def build(seed: int, version: str, device: torch.device):
    torch.manual_seed(seed)  # the only use of the global generator: initial parameters
    model = vae.build_model(CONFIG["implementation"]).to(device=device, dtype=torch.float32)
    vae.configure_case(model, arm(version)[0])
    model.train()
    return model


def streams(seed: int):
    """Minibatch order and reparameterization noise, from CPU generators seeded only by the seed."""
    return (torch.Generator().manual_seed(seed),
            torch.Generator().manual_seed(seed + CONFIG["noise_seed_offset"]))


def train_one(version, seed, x_train, val_trend, device, steps, out, log=print):
    model = build(seed, version, device)
    init_digest = parameter_digest(model)
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    order_gen, noise_gen = streams(seed)
    n, bs = len(x_train), CONFIG["batch_size"]
    case, beta = arm(version)
    history, diverged_at = [], None
    trace = {"loss": [], "R": [], "K": []}
    sync(device)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(n, (bs,), generator=order_gen)
        noise = torch.randn(bs, vae.LATENT_DIM, generator=noise_gen).to(device)
        x = x_train[idx].to(device)
        opt.zero_grad(set_to_none=True)
        result = vae.candidate_loss(model, x, noise, case, beta=beta)
        loss = result["loss"]
        loss.backward()
        opt.step()
        own = float(loss.detach())
        with torch.no_grad():  # minibatch terms of the declared objective, before this step's update
            o = result["outputs"]
            trace["R"].append(float(bernoulli_nll(o["logits"], x).mean()))
            trace["K"].append(float(0.5 * (o["mu"].square() + o["logvar"].exp() - 1 - o["logvar"]).sum(1).mean()))
        trace["loss"].append(own)
        if not math.isfinite(own):
            diverged_at = step  # kept as a result; the run stops here and is not replaced
        if diverged_at or step % CONFIG["eval_every"] == 0 or step == steps:
            m = evaluate(model, val_trend, device)
            m.update({"step": step, "train_loss_own_objective": own,
                      "elapsed_seconds": time.perf_counter() - start})
            history.append(m)
            log(f"{version:12s} seed {seed} step {step:5d}  R {m['R']:8.2f}  K {m['K']:8.2f}  "
                f"R+0.7K {m['declared_objective']:8.2f}  AU {m['active_units']}  "
                f"agg-KL {m['aggregate_gauss_kl_to_prior']:8.2f}  {m['elapsed_seconds']:6.1f}s")
            if diverged_at:
                break
    sync(device)
    train_seconds = time.perf_counter() - start
    torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "version": version,
                "seed": seed, "steps": steps, "init_parameter_sha256": init_digest},
               out / "checkpoints" / f"{version}_seed{seed}.pt")
    import numpy as np
    np.savez_compressed(out / "traces" / f"{version}_seed{seed}.npz",
                        **{k: np.asarray(v, dtype=np.float64) for k, v in trace.items()})
    return model, {"version": version, "seed": seed, "implementation": CONFIG["implementation"], "case": case, "train_beta": beta, "steps": steps,
                   "steps_completed": len(trace["loss"]), "history": history,
                   "diverged_at_step": diverged_at, "train_seconds": train_seconds,
                   "init_parameter_sha256": init_digest}


def parameter_digest(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def save_images(model, version, seed, x_test, device, out):
    """32 fixed test reconstructions (z = posterior mean) and 64 fixed prior samples."""
    from torchvision.utils import save_image

    model.eval()
    g = torch.Generator().manual_seed(CONFIG["display_seed"])
    ids = torch.randperm(len(x_test), generator=g)[:CONFIG["display_test_images"]]
    z = torch.randn(CONFIG["prior_samples"], vae.LATENT_DIM, generator=g)
    x = x_test[ids].to(device)
    recon = torch.sigmoid(model(x, torch.zeros(len(x), vae.LATENT_DIM, device=device))["logits"]).cpu()
    prior = torch.sigmoid(decode_latent(model, z.to(device))).cpu()
    save_image(torch.cat([x.cpu(), recon]), out / "images" / f"recon_{version}_seed{seed}.png",
               nrow=CONFIG["display_test_images"] // 2)
    save_image(prior, out / "images" / f"prior_{version}_seed{seed}.png", nrow=8)
    model.train()
    return ids.tolist()


# ---------------------------------------------------------------------------------------------------------
# Run


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return commit, dirty
    except Exception:
        return None, None


def run(args) -> pathlib.Path:
    device = select_device(args.device)
    CONFIG["implementation"] = args.implementation
    CONFIG["model"] = {"a": "MLPVAE A", "b": "ConvVAE B"}[args.implementation]
    out = args.out_root / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    (out / "images").mkdir()
    (out / "traces").mkdir()
    if args.beta_sweep:
        args.versions = list(args.versions) + [sweep_name(b) for b in CONFIG["beta_sweep"]]
    for v in args.versions:
        arm(v)  # validate before any training
    log_file = (out / "train.log").open("a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    x_all, x_test = load_mnist(args.data_root)
    train_ids, val_ids = split_ids(len(x_all))
    x_train, x_val = x_all[train_ids], x_all[val_ids]
    val_trend = x_val[:CONFIG["trend_val_images"]]
    config = {**CONFIG, "steps": args.steps, "seeds": args.seeds, "versions": args.versions}
    commit, dirty = git_state()
    files = [pathlib.Path(__file__), PILOT / "vae_models.py"]
    manifest = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_commit": commit, "git_dirty": dirty,
        "config": config, "args": {k: str(v) for k, v in vars(args).items()}, "device": str(device),
        "device_name": device_name(device), "torch": torch.__version__, "python": sys.version.split()[0],
        "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "split_sha256": hashlib.sha256(train_ids.numpy().tobytes() + val_ids.numpy().tobytes()).hexdigest(),
        "data_note": "MNIST pixels in [0, 1], not binarized; Bernoulli NLL as in the pilot",
        "test_set_use": "final evaluation only, once per model, after training",
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "split_ids.json").write_text(json.dumps({"train": train_ids.tolist(), "val": val_ids.tolist()}),
                                        encoding="utf-8")
    log(f"E3 {args.run_id}: {len(args.seeds)} seeds x {len(args.versions)} versions x {args.steps} steps "
        f"on {device} ({device_name(device)})")

    runs = []
    for seed in args.seeds:
        for version in args.versions:
            model, record = train_one(version, seed, x_train, val_trend, device, args.steps, out, log)
            record["final_val"] = evaluate(model, x_val, device)
            record["final_test"] = evaluate(model, x_test, device)
            record["display_test_ids"] = save_images(model, version, seed, x_test, device, out)
            record["final_parameters_finite"] = all(bool(torch.isfinite(q).all()) for q in model.parameters())
            runs.append(record)
            (out / "e3_runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
            t = record["final_test"]
            log(f"FINAL {version} seed {seed} test: R {t['R']:.2f}  K {t['K']:.2f}  R+K {t['neg_elbo']:.2f}  "
                f"R+0.7K {t['declared_objective']:.2f}  AU {t['active_units']}  "
                f"agg-KL {t['aggregate_gauss_kl_to_prior']:.2f}  ({record['train_seconds']:.0f}s)")

    # Pairing check: both versions of a seed must start from the same parameters.
    pairing = {}
    for seed in args.seeds:
        digests = {r["init_parameter_sha256"] for r in runs if r["seed"] == seed}
        pairing[str(seed)] = len(digests) == 1
    (out / "COMPLETED.json").write_text(json.dumps({
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "same_initial_parameters_per_seed": pairing}, indent=2), encoding="utf-8")
    log(f"RUN_FINISHED {out}  same init per seed: {pairing}")
    log_file.close()
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", default=time.strftime("e3_%Y%m%d_%H%M%S"))
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, ...")
    p.add_argument("--steps", type=int, default=CONFIG["steps"])
    p.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    p.add_argument("--versions", nargs="+", default=list(VERSIONS),
                   help=f"any of {', '.join(VERSIONS)}, or {SWEEP_PREFIX}<beta> for a correct-loss arm")
    p.add_argument("--implementation", choices=["a", "b"], default=CONFIG["implementation"],
                   help="catalog VAE: a = MLP (default, the midterm's E3), b = conv")
    p.add_argument("--beta-sweep", action="store_true",
                   help=f"also train the correct loss at beta in {CONFIG['beta_sweep']}")
    p.add_argument("--data-root", type=pathlib.Path, default=PILOT / "data")
    p.add_argument("--out-root", type=pathlib.Path, default=ROOT / "phase2" / "results" / "e3")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
