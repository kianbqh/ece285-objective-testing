"""Load one hash-verified specimen. Use separate processes for the two labels."""
import importlib.util
from pathlib import Path
import sys
import types

PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / ".local" / "silent-ddpm-20261211"


def load(label):
    """Return the historical GaussianDiffusion class for the selected specimen."""
    if label not in ("A", "B"):
        raise ValueError("Expected opaque label A or B")
    folder = RUNTIME / "opaque" / label
    if not folder.is_dir():
        raise FileNotFoundError("Missing specimen directory")
    shared = str(PROJECT / ".local" / "e2-env" / "site")
    if shared not in sys.path:
        sys.path.append(shared)
    sys.dont_write_bytecode = True
    package_name = "denoising_diffusion_pytorch"
    package_dir = folder / package_name
    previous = sys.modules.get(package_name)
    if previous is not None and getattr(previous, "_specimen_label", None) != label:
        raise RuntimeError("Use a fresh process for each specimen")
    module_name = package_name + "." + package_name
    if module_name in sys.modules:
        return sys.modules[module_name].GaussianDiffusion
    package = types.ModuleType(package_name)
    package.__path__ = [str(package_dir)]
    package._specimen_label = label
    sys.modules[package_name] = package
    spec = importlib.util.spec_from_file_location(module_name, package_dir / (package_name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.GaussianDiffusion
