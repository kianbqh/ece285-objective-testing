"""Read-only environment report; never overwrite historical evidence."""
import importlib.metadata as metadata
import json
import sys
import torch

packages = {}
for name in ("torch", "torchvision", "numpy", "Pillow", "transformers", "huggingface-hub", "pyarrow", "safetensors"):
    try:
        packages[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        packages[name] = None
ready = torch.cuda.is_available()
print(json.dumps({"python": sys.version.split()[0], "packages": packages, "cuda_available": ready, "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if ready else None, "scope": "imports/device discovery only, no training or kernel witness"}, indent=2))
