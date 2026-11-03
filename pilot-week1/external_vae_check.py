"""Beta-gradient invariant on an unchanged, commit-pinned external BetaVAE.

This is an explicit integration/adaptation demonstration, not a blinded defect
benchmark or evidence that one checker outperforms another. No upstream loss,
forward method, reparameterization, or model class is patched.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from abc import abstractmethod
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Must precede the torch import and any CUDA context creation in this process.
# Existing supported deterministic configurations remain valid and are logged.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.nn import functional as F


SOURCE_ROOT = Path(__file__).resolve().parent / "sources" / "external_vae"
COMMIT = "a6896b944c918dd7030e7d795a8c13e5c6345ec7"
SOURCE_HASHES = {
    "beta_vae.py": "1516d675e9d47b154dcd2e5307448fcfddafcc7d7ac5fb7cd85042a4ceb45168",
    "base.py": "d0e590629a8002453413c47ae110979b8720a0ddc64a54185a223e5a742eb61a",
    "types_.py": "88eabf6baeed1194882b4877746ecb90d48f83b411409a5638f52ff1b3385d46",
    "LICENSE.md": "df2efd09b3e90cc2880cfb444af6c786c863967fd09bdc12137e0f2e016f78f1",
}
DECODER_PREFIXES = ("decoder_input.", "decoder.", "final_layer.")
ENGINEERING_REVISION = "cuda_determinism_and_output_residuals_2026-10-21"


@contextmanager
def deterministic_execution():
    """Select deterministic kernels without changing numerical pass criteria."""
    previous = {
        "enabled": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.use_deterministic_algorithms(previous["enabled"], warn_only=previous["warn_only"])
        torch.backends.cudnn.benchmark = previous["benchmark"]
        torch.backends.cudnn.deterministic = previous["cudnn_deterministic"]
        torch.backends.cudnn.allow_tf32 = previous["cudnn_tf32"]
        torch.backends.cuda.matmul.allow_tf32 = previous["matmul_tf32"]


def _rng_digest(state: torch.Tensor) -> str:
    return hashlib.sha256(bytes(state.cpu().tolist())).hexdigest()


def verify_sources(source_root: Path = SOURCE_ROOT) -> dict[str, str]:
    """Validate against committed hashes, not only an editable manifest."""
    manifest = json.loads((source_root / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest["commit"] != COMMIT:
        raise ValueError("The external-source manifest does not match the pinned commit.")
    actual = {}
    for name, expected in SOURCE_HASHES.items():
        actual[name] = hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        if actual[name] != expected:
            raise ValueError(f"External source hash mismatch: {name}")
    return actual


def load_external_beta_vae(source_root: Path = SOURCE_ROOT) -> type[nn.Module]:
    """Execute original types and the exact BaseVAE/BetaVAE AST class nodes.

    Loading only the classes avoids the repository's broad models/__init__.py
    imports. Class bodies and bases are unchanged, including the upstream
    hard-coded decoder shape. In particular, BaseVAE is NOT replaced by nn.Module.
    """
    verify_sources(source_root)
    namespace: dict[str, Any] = {
        "__name__": "external_antixk_beta_vae",
        "torch": torch,
        "nn": nn,
        "F": F,
        "abstractmethod": abstractmethod,
    }
    types_path = source_root / "types_.py"
    # The reviewed types file contains typing imports and a TypeVar alias only.
    exec(compile(types_path.read_text(encoding="utf-8"), str(types_path), "exec", dont_inherit=True), namespace)
    for file_name, class_name in (("base.py", "BaseVAE"), ("beta_vae.py", "BetaVAE")):
        path = source_root / file_name
        parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        selected = [node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == class_name]
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one unmodified {class_name} class.")
        class_module = ast.Module(body=selected, type_ignores=[])
        exec(compile(class_module, str(path), "exec", dont_inherit=True), namespace)
    return namespace["BetaVAE"]


def build_external_model(device: str = "cpu", dtype: torch.dtype = torch.float64) -> nn.Module:
    external_class = load_external_beta_vae()
    # Upstream decode() has view(-1, 512, 2, 2); the final width must stay 512.
    model = external_class(
        in_channels=3,
        latent_dim=4,
        hidden_dims=[8, 16, 16, 16, 512],
        beta=0.2,
        loss_type="H",
    )
    return model.to(device=device, dtype=dtype).eval()


def _flatten(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.detach().reshape(-1) for tensor in tensors])


def run_external_check(
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
    batch_size: int = 2,
    seed: int = 285,
    atol: float = 1e-10,
    rtol: float = 1e-8,
) -> dict[str, Any]:
    """Compare immediate decoder gradients at beta=.2 and beta=1.3.

    Fixed parameters, buffers, minibatch, and restored RNG ensure identical
    reparameterization noise. There is no optimizer step or training trajectory.
    The independent comparison is deliberately not counted as checker advantage.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    target_device = torch.device(device)
    if target_device.type not in ("cpu", "cuda"):
        raise ValueError("This RNG-control implementation supports cpu or cuda.")
    if target_device.type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Start a fresh process with CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8.")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    cuda_devices = []
    if target_device.type == "cuda":
        cuda_devices = [target_device.index if target_device.index is not None else torch.cuda.current_device()]

    hashes = verify_sources()
    with deterministic_execution(), torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        model = build_external_model(str(target_device), dtype)
        # Synthetic inputs isolate the mathematical invariant; no dataset claim.
        x = (2.0 * torch.rand(batch_size, 3, 64, 64, dtype=dtype) - 1.0).to(target_device)
        initial_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(target_device).clone() if cuda_devices else None
        named_parameters = list(model.named_parameters())
        decoder_indices = [i for i, (name, _) in enumerate(named_parameters) if name.startswith(DECODER_PREFIXES)]
        encoder_indices = [i for i in range(len(named_parameters)) if i not in decoder_indices]
        if not decoder_indices or not encoder_indices:
            raise RuntimeError("The reviewed decoder/encoder parameter partition is empty.")

        evaluations = []
        for beta in (0.2, 1.3):
            model.load_state_dict(initial_state, strict=True)
            model.beta = beta
            model.num_iter = 0
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, target_device)
            outputs = model(x)
            rng_after_forward = {"cpu": _rng_digest(torch.get_rng_state())}
            if cuda_rng is not None:
                rng_after_forward["cuda"] = _rng_digest(torch.cuda.get_rng_state(target_device))
            losses = model.loss_function(*outputs, M_N=1.0)
            gradients = torch.autograd.grad(losses["loss"], tuple(parameter for _, parameter in named_parameters))
            evaluations.append({
                "beta": beta,
                "loss": losses["loss"].detach(),
                "reconstruction_loss": losses["Reconstruction_Loss"].detach(),
                "kl": losses["KLD"].detach(),
                "outputs": [value.detach().clone() for value in outputs],
                "rng_after_forward": rng_after_forward,
                "decoder_grad": _flatten([gradients[i] for i in decoder_indices]),
                "encoder_grad": _flatten([gradients[i] for i in encoder_indices]),
            })

        low, high = evaluations
        decoder_difference = high["decoder_grad"] - low["decoder_grad"]
        encoder_difference = high["encoder_grad"] - low["encoder_grad"]
        outputs_identical = all(torch.equal(a, b) for a, b in zip(low["outputs"], high["outputs"]))
        output_residuals = {}
        for name, left, right in zip(("reconstruction", "input", "mu", "log_var"), low["outputs"], high["outputs"]):
            difference = right - left
            output_residuals[name] = {
                "exactly_equal": bool(torch.equal(left, right)),
                "max_abs_difference": float(difference.abs().max()),
                "absolute_l2_difference": float(difference.norm()),
                "different_element_count": int(torch.count_nonzero(left != right)),
                "element_count": left.numel(),
            }
        actual_loss_delta = high["loss"] - low["loss"]
        predicted_loss_delta = (high["beta"] - low["beta"]) * low["kl"]
        beta_connected = bool(
            torch.isclose(actual_loss_delta, predicted_loss_delta, atol=atol, rtol=rtol)
            and predicted_loss_delta.abs() > atol
        )
        decoder_invariant = bool(torch.allclose(low["decoder_grad"], high["decoder_grad"], atol=atol, rtol=rtol))
        encoder_changed = bool(encoder_difference.norm() > atol)
        finite = all(bool(torch.isfinite(row[key]).all()) for row in evaluations for key in ("loss", "decoder_grad", "encoder_grad"))
        passed = finite and outputs_identical and beta_connected and decoder_invariant and encoder_changed

        contract_path = Path(__file__).resolve().parent / "contracts.py"
        contract_result = None
        contract_hash = None
        if contract_path.is_file():
            contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()
            spec = importlib.util.spec_from_file_location("external_vae_shared_contracts", contract_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Cannot load the shared contracts.py module.")
            shared_contracts = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(shared_contracts)

            def loss_at_beta(beta: float) -> torch.Tensor:
                model.load_state_dict(initial_state, strict=True)
                model.beta = beta
                model.num_iter = 0
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, target_device)
                return model.loss_function(*model(x), M_N=1.0)["loss"]

            contract_result = shared_contracts.vae_beta_invariance(
                loss_at_beta,
                [named_parameters[i][1] for i in decoder_indices],
                atol=atol,
                rtol=rtol,
            )
            passed = passed and contract_result["passed"] and not contract_result.get("vacuous_zero_response", False)

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "engineering_revision": ENGINEERING_REVISION,
            "adapter_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope": "external unmodified-source adaptation demo; not a blinded defect benchmark",
            "counts_toward_detection_advantage": False,
            "checker": "shared contracts.py::vae_beta_invariance" if contract_result is not None else "standalone fallback; contracts.py unavailable",
            "shared_contract_sha256": contract_hash,
            "shared_contract_result": contract_result,
            "repository": "https://github.com/AntixK/PyTorch-VAE",
            "commit": COMMIT,
            "source_sha256": hashes,
            "loss_function_modified": False,
            "model_class_modified": False,
            "base_class_replaced": False,
            "model": {"hidden_dims": [8, 16, 16, 16, 512], "latent_dim": 4, "loss_type": "H", "M_N": 1.0, "mode": "eval", "parameters": sum(p.numel() for p in model.parameters())},
            "input": {"kind": "synthetic uniform [-1,1]", "shape": list(x.shape), "seed": seed},
            "device": str(target_device),
            "dtype": str(dtype),
            "torch_version": torch.__version__,
            "execution_settings": {
                "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            },
            "tolerance": {"atol": atol, "rtol": rtol},
            "decoder_parameter_names": [named_parameters[i][0] for i in decoder_indices],
            "decoder_parameter_count": sum(named_parameters[i][1].numel() for i in decoder_indices),
            "evaluations": [{key: float(row[key]) for key in ("beta", "loss", "reconstruction_loss", "kl")} for row in evaluations],
            "paired_outputs_identical": outputs_identical,
            "paired_outputs_criterion": "torch.equal for every returned forward tensor; unchanged exact equality",
            "paired_output_residuals": output_residuals,
            "paired_post_forward_rng_identical": low["rng_after_forward"] == high["rng_after_forward"],
            "post_forward_rng_sha256": [row["rng_after_forward"] for row in evaluations],
            "beta_connected_positive_control": beta_connected,
            "encoder_gradient_changed_positive_control": encoder_changed,
            "encoder_gradient_delta_l2": float(encoder_difference.norm()),
            "decoder_gradient_norm": float(low["decoder_grad"].norm()),
            "decoder_gradient_delta_l2": float(decoder_difference.norm()),
            "decoder_gradient_max_abs_difference": float(decoder_difference.abs().max()),
            "actual_loss_delta": float(actual_loss_delta),
            "expected_loss_delta_from_original_kl": float(predicted_loss_delta),
            "finite": finite,
            "decoder_gradient_invariant": decoder_invariant,
            "passed": passed,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=285)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    result = run_external_check(args.device, getattr(torch, args.dtype), args.batch_size, args.seed, args.atol, args.rtol)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
