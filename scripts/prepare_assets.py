"""Prepare fixed-version pilot data without rewriting historical inventories."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "pilot-week1"
REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
EXPECTED_SHA256 = "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate existing data only; no downloads or inventory writes")
    args = parser.parse_args()
    if not args.check:
        for key, part in {"HF_HOME": "cache/huggingface", "PIP_CACHE_DIR": "cache/pip", "TORCH_HOME": "cache/torch", "TEMP": "tmp", "TMP": "tmp"}.items():
            path = PILOT / part
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        (PILOT / "data").mkdir(parents=True, exist_ok=True)
    import numpy as np
    from torchvision.datasets import MNIST
    mnist = MNIST(str(PILOT / "data"), train=True, download=not args.check)
    output = PILOT / "data/cifar10_pilot.npz"
    source_digest = None
    if not output.exists():
        if args.check:
            raise FileNotFoundError(output)
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        from PIL import Image
        source = Path(hf_hub_download(repo_id="uoft-cs/cifar10", repo_type="dataset", revision=REVISION, filename="plain_text/train-00000-of-00001.parquet", cache_dir=str(PILOT / "cache/huggingface/hub"), token=False))
        source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if source_digest != EXPECTED_SHA256:
            raise ValueError("CIFAR source SHA256 mismatch")
        records = pq.read_table(source).slice(0, 2048).to_pylist()
        images = [np.asarray(Image.open(io.BytesIO(row["img"]["bytes"])).convert("RGB"), dtype=np.uint8) for row in records]
        np.savez_compressed(output, images=np.stack(images), labels=np.array([row["label"] for row in records]), indices=np.arange(len(records)))
    with np.load(output, allow_pickle=False) as data:
        if data["images"].shape != (2048, 32, 32, 3) or data["images"].dtype != np.uint8:
            raise ValueError("Unexpected CIFAR pilot shape/dtype")
        if data["labels"].shape != (2048,) or not np.array_equal(data["indices"], np.arange(2048)):
            raise ValueError("Unexpected CIFAR pilot labels/indices")
    record = {"mnist_training_count": len(mnist), "cifar_pilot_rows": 2048, "fixed_revision": REVISION, "expected_source_sha256": EXPECTED_SHA256, "source_verified_this_call": source_digest is not None, "npz_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "mode": "check_existing" if args.check else "prepare", "scope": "existing NPZ shape/index checks do not independently verify original source provenance"}
    if not args.check:
        inventory = ROOT / ".local/assets.json"
        inventory.parent.mkdir(exist_ok=True)
        inventory.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))

if __name__ == "__main__":
    main()
