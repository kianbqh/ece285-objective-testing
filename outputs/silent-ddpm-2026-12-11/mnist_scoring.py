"""Score unlabelled MNIST samples against the course's frozen classifier and test set.

Run from the project checkout with either a float BCHW .npy array or a torch
tensor file. The caller must specify its pixel scale. Output includes file
fingerprints and the number of observations used on each side.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import MNIST

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "phase2/followup"))
import gmm_fid

CLASSIFIER = PROJECT / "phase2/results/e3d/e3d_01/classifier.pt"
MNIST_ROOT = PROJECT / "pilot-week1/data"


def normalized_images(images, scale):
    x = torch.as_tensor(images).detach().cpu()
    if x.ndim == 3:
        x = x.unsqueeze(1)
    if x.ndim != 4 or x.shape[1:] != (1, 28, 28) or len(x) < 2:
        raise ValueError("Expected at least two 28x28 grayscale samples")
    if scale == "byte":
        if x.dtype != torch.uint8:
            raise ValueError("byte input must use uint8")
        return x.float().div(255)
    bounds = {"unit": (0., 1.), "symmetric": (-1., 1.)}
    lower, upper = bounds[scale]
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("Expected finite floating-point pixels")
    if x.min() < lower or x.max() > upper:
        raise ValueError(f"Pixels fall outside the declared [{lower}, {upper}] interval")
    x = x.float()
    return (x + 1) / 2 if scale == "symmetric" else x


class MNISTScorer:
    """Cache statistics of the 10,000 reference images when scoring both labels."""

    def __init__(self, data_root=MNIST_ROOT, checkpoint=CLASSIFIER):
        self.model = gmm_fid.Classifier().eval()
        self.model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        real = MNIST(str(data_root), train=False, download=False).data
        normalized = normalized_images(real, "byte")
        self.reference = gmm_fid.stats(gmm_fid.features(self.model, normalized))
        self.reference_count = len(real)
        self.reference_sha = hashlib.sha256(normalized.contiguous().numpy().tobytes()).hexdigest()
        self.classifier_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()

    @torch.inference_mode()
    def score(self, images, scale):
        x = normalized_images(images, scale)
        generated = gmm_fid.features(self.model, x)
        distance = gmm_fid.fid(gmm_fid.stats(generated), self.reference)
        return {
            "metric": "Frechet distance in frozen MNIST classifier features",
            "feature_dim": int(generated.shape[1]),
            "feature_fd": distance,
            "n_generated": len(x),
            "n_real": self.reference_count,
            "sample_pixel_mean": float(x.double().mean()),
            "declared_pixel_scale": scale,
            "classifier_sha256": self.classifier_sha,
            "reference_float32_sha256": self.reference_sha,
            "generated_float32_sha256": hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="A .npy array or a .pt tensor")
    parser.add_argument("--scale", required=True, choices=["unit", "symmetric", "byte"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.samples.suffix.lower() == ".npy":
        data = np.load(args.samples, allow_pickle=False)
    else:
        data = torch.load(args.samples, map_location="cpu", weights_only=True)
    print(json.dumps(MNISTScorer().score(data, args.scale), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
