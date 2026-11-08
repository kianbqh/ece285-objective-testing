"""Model states for the E1 sweep beyond random initialization.

Trains each local implementation with the *declared* (canonical) loss in
float32 and saves snapshots at fixed steps, so the checks can be probed on
partly and fully trained parameters. Also builds one designed state,
``forced_prior``, where the VAE posterior heads are zeroed so every posterior
equals N(0, I): there grad_phi K_ref = 0 exactly, and the encoder rule has no
power (Proposition 1 caveat). Checkpoints are .pt files (git-ignored).
"""

from __future__ import annotations

import json
import pathlib
import time

import torch

import run_e1  # sets up sys.path for the pilot modules
import ddpm_models as ddpm
import vae_models as vae

TRAIN_SEED = 285
TRAIN_STEPS = (0, 100, 1000, 5000)
TRAIN_BATCH = 64
TRAIN_LR = 1e-3


def state_name(step: int) -> str:
    return f"step_{step}"


def checkpoint_path(root: pathlib.Path, family: str, impl: str, state: str) -> pathlib.Path:
    return root / f"{family}_{impl.upper()}_{state}.pt"


def _pool(ds, family: str, device: torch.device, limit: int | None) -> torch.Tensor:
    if isinstance(ds, torch.Tensor):
        x = ds[:limit] if limit else ds
    elif isinstance(getattr(ds, "data", None), torch.Tensor):  # MNIST: uint8 [N, 28, 28]
        data = ds.data[:limit] if limit else ds.data
        x = data.unsqueeze(1).float() / 255.0
    else:
        n = min(limit or len(ds), len(ds))
        x = torch.stack([ds[i][0] for i in range(n)])
    x = x.to(device)
    return x if family == "vae" else x * 2 - 1


def train(family: str, impl: str, ds, device: torch.device, root: pathlib.Path,
          steps: tuple[int, ...] = TRAIN_STEPS, log_every: int = 500) -> dict:
    """Train with the canonical loss; save a float32 state at every step in ``steps``."""
    root.mkdir(parents=True, exist_ok=True)
    mod = vae if family == "vae" else ddpm
    torch.manual_seed(TRAIN_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(TRAIN_SEED)
    model = mod.build_model(impl).to(device).train()
    mod.configure_case(model, "canonical")
    opt = torch.optim.Adam(model.parameters(), lr=TRAIN_LR)
    pool = _pool(ds, family, device, None)
    gen = torch.Generator(device=device).manual_seed(TRAIN_SEED)
    losses, saved, start = [], {}, time.perf_counter()

    def save(step: int) -> None:
        path = checkpoint_path(root, family, impl, state_name(step))
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save({"state_dict": state, "family": family, "implementation": impl.upper(),
                    "step": step, "seed": TRAIN_SEED, "batch": TRAIN_BATCH, "lr": TRAIN_LR}, path)
        saved[state_name(step)] = str(path)

    last = max(steps)
    for step in range(last + 1):
        if step in steps:
            save(step)
        if step == last:
            break
        idx = torch.randint(len(pool), (TRAIN_BATCH,), device=device, generator=gen)
        x = pool[idx]
        if family == "vae":
            noise = torch.randn(TRAIN_BATCH, vae.LATENT_DIM, device=device, generator=gen)
            loss = vae.candidate_loss(model, x, noise, "canonical", beta=run_e1.VAE_BETA)["loss"]
        else:
            noise = torch.randn(x.shape, device=device, generator=gen)
            t = torch.randint(0, 1000, (TRAIN_BATCH,), device=device, generator=gen)
            loss = ddpm.candidate_loss(model, x, noise, t, "canonical")["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and step % log_every == 0:
            print(f"TRAIN {family} {impl.upper()} step {step}/{last} loss={losses[-1]:.5g}", flush=True)

    record = {"family": family, "implementation": impl.upper(), "steps": list(steps),
              "saved": saved, "seconds": time.perf_counter() - start,
              "loss_first20_mean": sum(losses[:20]) / max(1, len(losses[:20])),
              "loss_last100_mean": sum(losses[-100:]) / max(1, len(losses[-100:]))}
    (root / f"{family}_{impl.upper()}_training.json").write_text(json.dumps(record, indent=2))
    return record


def forced_prior(state_dict: dict, impl: str) -> dict:
    """Zero the VAE posterior heads: mu = 0 and log sigma^2 = 0 for every input."""
    state = {k: v.clone() for k, v in state_dict.items()}
    prefixes = (("encoder.mean.", "encoder.log_variance.") if impl.lower() == "a"
                else ("posterior_statistics.",))
    hit = [k for k in state if k.startswith(prefixes)]
    if not hit:
        raise KeyError(f"no posterior-head parameters found for implementation {impl}")
    for k in hit:
        state[k].zero_()
    return state


def load_state(root: pathlib.Path, family: str, impl: str, state: str) -> dict:
    """Return a state dict for ``step_<n>`` or ``forced_prior`` (VAE, built from the last step)."""
    if state == "forced_prior":
        if family != "vae":
            raise ValueError("forced_prior is defined for the VAE only")
        base = load_state(root, family, impl, state_name(max(TRAIN_STEPS)))
        return forced_prior(base, impl)
    path = checkpoint_path(root, family, impl, state)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run sweep_e1.py --train first")
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
