"""Shared setup for the follow-up experiments (group A of the final-report plan).

Every follow-up reuses the E1 catalog, probe construction and rules, and the E3 training code, so the same
16 variants and the same probes appear in every table.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1_DIR = ROOT / "phase2" / "e1"
E3_DIR = ROOT / "phase2" / "e3"
PILOT = ROOT / "pilot-week1"
for p in (str(PILOT), str(E3_DIR), str(E1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import ddpm_models as ddpm  # noqa: E402
import math_baselines as ref  # noqa: E402
import predictions as pred  # noqa: E402
import rules  # noqa: E402
import run_e1  # noqa: E402
import vae_models as vae  # noqa: E402

FAMILIES = ("vae", "ddpm")
IMPLEMENTATIONS = ("a", "b")
BETA = run_e1.VAE_BETA  # 0.7, the declared beta
DDPM_PIXELS = 3 * 32 * 32
DTYPES = {"float64": torch.float64, "float32": torch.float32}
# Tolerances of the E1 report: float64 as frozen, float32 as calibrated in the sweep (L4).
TOLERANCES = {
    "float64": {"atol": 1e-7, "rtol": 1e-5, "input_tol": 1e-8},
    "float32": {"atol": 1e-5, "rtol": 1e-3, "input_tol": 1e-5},
}


def cases(family: str) -> list[str]:
    c = pred.CATALOG[family]
    return c["correct"] + c["incorrect"]


def is_bug(family: str, case: str) -> bool:
    return case in pred.CATALOG[family]["incorrect"]


def load_dataset(family: str, data_root: pathlib.Path | None = None):
    return run_e1.load_dataset(family, data_root or PILOT / "data")


def declared_weights(case: str, t: torch.Tensor, dtype, device) -> torch.Tensor:
    """Per-example weights from the specification of each correct variant (as in E1)."""
    if case == "weighted_mse":
        return 0.5 + t.to(dtype) / 999.0
    return torch.ones(t.shape[0], device=device, dtype=dtype)


def probe(family: str, impl: str, case: str, seed: int, ds, device=torch.device("cpu"),
          dtype: str = "float64", batch: int = 4, state_dict: dict | None = None) -> dict:
    """One probe point built exactly as in E1 (random images, seeded init, fixed noise and timesteps)."""
    cfg = run_e1.ProbeConfig(batch=batch, images="random", dtype=dtype, gradcheck=False,
                             timesteps="random" if batch != 4 else run_e1.TIMESTEPS)
    torch_dtype = DTYPES[dtype]
    torch.manual_seed(seed)
    mod = vae if family == "vae" else ddpm
    model = mod.build_model(impl)
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model = model.to(device=device, dtype=torch_dtype).eval()
    mod.configure_case(model, case)
    x = run_e1.probe_images(ds, family, seed, cfg).to(device=device, dtype=torch_dtype)
    t = run_e1.probe_timesteps(cfg, seed, device)
    if family == "vae":
        noise = torch.randn(batch, vae.LATENT_DIM, device=device, dtype=torch_dtype)
        weights = None
    else:
        noise = torch.randn_like(x)
        weights = declared_weights(case, t, torch_dtype, device)
    return {"family": family, "impl": impl, "case": case, "seed": seed, "model": model, "x": x,
            "noise": noise, "t": t, "weights": weights, "dtype": dtype,
            "params": list(model.parameters())}


def candidate(p: dict, model=None) -> dict:
    """The catalog candidate's loss at the probe (VAE at the declared beta)."""
    m = p["model"] if model is None else model
    if p["family"] == "vae":
        return vae.candidate_loss(m, p["x"], p["noise"], p["case"], beta=BETA)
    return ddpm.candidate_loss(m, p["x"], p["noise"], p["t"], p["case"])


# ---------------------------------------------------------------------------------------------------------
# Output helpers


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"),
            "dirty": bool(status) if status is not None else None}


def write(out: pathlib.Path, name: str, data: dict, markdown: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    data = {"experiment": name, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git": git_state(), "torch": torch.__version__, **data}
    (out / f"{name}.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    (out / f"{name}.md").write_text(markdown.rstrip() + "\n", encoding="utf-8")
    print(markdown, flush=True)


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def rate(k: int, n: int) -> str:
    return f"{k}/{n}" if n else "n/a"
