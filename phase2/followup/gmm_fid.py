"""A5a + A6: sample quality of every E3 model, from the prior and from a Gaussian mixture fitted to its codes.

    python phase2/followup/gmm_fid.py --e3-run phase2/results/e3/<run-id> --out phase2/results/followup/<run-id>

A6 (metric). A small MNIST classifier is trained once on the E3 training split. FID is computed on its
128-dimensional penultimate features between 10,000 generated images and the 10,000 official test images.
The same classifier and sample sizes are used for every model, so the numbers compare models with each other
and are not comparable with Inception FID in the literature. Real training images give the floor.

A5a (repair without retraining). For each model, a 10-component full-covariance Gaussian mixture is fitted to
the posterior means of 10,000 training images and sampled (ex-post density estimation, Ghosh et al. 2020). If
this restores the samples of the KL-omitted model, the error broke the match between codes and prior and left
the decoder usable.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
from torch import nn

from common import PILOT, table, vae, write
import run_e3  # noqa: E402  (E3 data split and settings)

CLS_SEED, PRIOR_SEED, GMM_SEED = 0, 5050, 6060
SETTINGS = {"samples": 10000, "gmm_components": 10, "gmm_fit_images": 10000, "gmm_iters": 300,
            "classifier_epochs": 2, "classifier_batch": 128}
BUG_ORDER = ("canonical", "beta_all", "kl_omitted", "kl_sign", "detach_recon")


# ---------------------------------------------------------------------------------------------------------
# Feature classifier


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 5 * 5, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.features(x))


def train_classifier(x, y, x_val, y_val, log=print):
    torch.manual_seed(CLS_SEED)
    model = Classifier()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(CLS_SEED)
    bs = SETTINGS["classifier_batch"]
    for epoch in range(SETTINGS["classifier_epochs"]):
        perm = torch.randperm(len(x), generator=gen)
        model.train()
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(x[idx]), y[idx]).backward()
            opt.step()
        acc = accuracy(model, x_val, y_val)
        log(f"classifier epoch {epoch + 1}: validation accuracy {acc:.4f}")
    model.eval()
    return model, acc


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    pred = torch.cat([model(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)])
    return float((pred == y).float().mean())


@torch.no_grad()
def features(model, x) -> np.ndarray:
    return torch.cat([model.features(x[i:i + 1000].float()) for i in range(0, len(x), 1000)]).double().numpy()


def stats(f: np.ndarray):
    return f.mean(0), np.cov(f, rowvar=False)


def fid(s1, s2) -> float:
    (m1, c1), (m2, c2) = s1, s2
    w, v = np.linalg.eigh(c1)
    root = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = root @ c2 @ root
    tr = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * tr)


# ---------------------------------------------------------------------------------------------------------
# Gaussian mixture (EM, full covariance), numpy only


def _logpdf(x, mean, chol):
    d = x.shape[1]
    sol = np.linalg.solve(chol, (x - mean).T)
    return -0.5 * (sol ** 2).sum(0) - np.log(np.diag(chol)).sum() - 0.5 * d * np.log(2 * np.pi)


def fit_gmm(x: np.ndarray, k: int, seed: int, iters: int):
    rng = np.random.default_rng(seed)
    n, d = x.shape
    centers = [x[rng.integers(n)]]
    for _ in range(1, k):  # k-means++ initialization
        d2 = np.min(((x[:, None, :] - np.asarray(centers)[None]) ** 2).sum(-1), 1)
        centers.append(x[rng.choice(n, p=d2 / d2.sum())])
    mean = np.asarray(centers)
    reg = 1e-6 * float(np.var(x, 0).mean() + 1e-12)
    cov = np.repeat((np.cov(x, rowvar=False) + reg * np.eye(d))[None], k, 0)
    w = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(iters):
        chol = np.linalg.cholesky(cov)
        logp = np.stack([_logpdf(x, mean[j], chol[j]) for j in range(k)], 1) + np.log(w)
        top = logp.max(1, keepdims=True)
        lse = top[:, 0] + np.log(np.exp(logp - top).sum(1))
        r = np.exp(logp - lse[:, None])
        nk = r.sum(0) + 1e-12
        w = nk / n
        mean = (r.T @ x) / nk[:, None]
        for j in range(k):
            diff = x - mean[j]
            cov[j] = (r[:, j, None] * diff).T @ diff / nk[j] + reg * np.eye(d)
        ll = float(lse.mean())
        if abs(ll - prev) < 1e-7 * max(1.0, abs(ll)):
            break
        prev = ll
    return w / w.sum(), mean, cov


def sample_gmm(gmm, n: int, seed: int) -> np.ndarray:
    w, mean, cov = gmm
    rng = np.random.default_rng(seed)
    comp = rng.choice(len(w), size=n, p=w)
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, mean.shape[1]))
    return mean[comp] + np.einsum("nij,nj->ni", chol[comp], z)


# ---------------------------------------------------------------------------------------------------------


@torch.no_grad()
def decode(model, z: np.ndarray) -> torch.Tensor | None:
    zt = torch.from_numpy(z).float()
    if not torch.isfinite(zt).all():
        return None
    out = torch.cat([torch.sigmoid(run_e3.decode_latent(model, zt[i:i + 2000])) for i in range(0, len(zt), 2000)])
    return out if torch.isfinite(out).all() else None


@torch.no_grad()
def codes(model, x) -> np.ndarray:
    zero = torch.zeros(1, vae.LATENT_DIM)
    return torch.cat([model(x[i:i + 2000], zero.expand(len(x[i:i + 2000]), -1))["mu"]
                      for i in range(0, len(x), 2000)]).double().numpy()


def evaluate_model(state, x_fit, clf, real_stats, implementation="a") -> dict:
    model = vae.build_model(implementation)
    model.load_state_dict(state)
    model.eval()
    n = SETTINGS["samples"]
    res = {}
    z_prior = np.random.default_rng(PRIOR_SEED).standard_normal((n, vae.LATENT_DIM))
    imgs = decode(model, z_prior)
    res["fid_prior"] = fid(stats(features(clf, imgs)), real_stats) if imgs is not None else None
    mu = codes(model, x_fit)
    res["code_scale"] = float(np.abs(mu).max()) if np.isfinite(mu).all() else None
    gmm_imgs = None
    try:
        center, scale = mu.mean(0), mu.std(0) + 1e-12  # fit on standardized codes, then map back
        gmm = fit_gmm((mu - center) / scale, SETTINGS["gmm_components"], GMM_SEED, SETTINGS["gmm_iters"])
        z = sample_gmm(gmm, n, GMM_SEED) * scale + center
        gmm_imgs = decode(model, z)
        res["fid_gmm"] = fid(stats(features(clf, gmm_imgs)), real_stats) if gmm_imgs is not None else None
    except Exception as exc:  # e.g. codes of the diverged kl_sign model
        res["fid_gmm"], res["gmm_error"] = None, repr(exc)
    return res, imgs, gmm_imgs


def save_grid(imgs, path):
    from torchvision.utils import save_image
    if imgs is not None:
        save_image(imgs[:64], path, nrow=8)


def panel(paths_by_row, out_path):
    from PIL import Image
    tiles = [[Image.open(p) if p and p.exists() else None for p in row] for row in paths_by_row]
    first = next(t for row in tiles for t in row if t is not None)
    w, h = first.size
    gap = 8
    img = Image.new("RGB", (len(tiles[0]) * (w + gap) - gap, len(tiles) * (h + gap) - gap), "white")
    for i, row in enumerate(tiles):
        for j, t in enumerate(row):
            if t is not None:
                img.paste(t, (j * (w + gap), i * (h + gap)))
    img.save(out_path)


def fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def span(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    return fmt(min(vals)) if fmt(min(vals)) == fmt(max(vals)) else f"{fmt(min(vals))} to {fmt(max(vals))}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e3-run", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--data-root", type=pathlib.Path, default=PILOT / "data")
    ap.add_argument("--samples", type=int, default=SETTINGS["samples"])
    args = ap.parse_args(argv)
    SETTINGS["samples"] = args.samples
    start = time.perf_counter()
    out = args.out
    (out / "a5_images").mkdir(parents=True, exist_ok=True)

    from torchvision.datasets import MNIST
    train = MNIST(str(args.data_root), train=True, download=False)
    test = MNIST(str(args.data_root), train=False, download=False)
    x_all, y_all = train.data.unsqueeze(1).float() / 255.0, train.targets
    x_test, y_test = test.data.unsqueeze(1).float() / 255.0, test.targets
    train_ids, val_ids = run_e3.split_ids(len(x_all))
    clf, val_acc = train_classifier(x_all[train_ids], y_all[train_ids], x_all[val_ids], y_all[val_ids])
    test_acc = accuracy(clf, x_test, y_test)
    torch.save(clf.state_dict(), out / "a6_classifier.pt")
    real = stats(features(clf, x_test))
    n = SETTINGS["samples"]
    floor_train = fid(stats(features(clf, x_all[train_ids[:n]])), real)
    x_fit = x_all[train_ids[:SETTINGS["gmm_fit_images"]]]

    runs = json.loads((args.e3_run / "e3_runs.json").read_text())
    results = []
    for r in runs:
        v, s = r["version"], r["seed"]
        state = torch.load(args.e3_run / "checkpoints" / f"{v}_seed{s}.pt", map_location="cpu")["state_dict"]
        res, imgs, gmm_imgs = evaluate_model(state, x_fit, clf, real, r.get("implementation", "a"))
        if v in BUG_ORDER:
            save_grid(imgs, out / "a5_images" / f"prior_{v}_seed{s}.png")
            save_grid(gmm_imgs, out / "a5_images" / f"gmm_{v}_seed{s}.png")
        results.append({"version": v, "seed": s, "train_beta": r.get("train_beta"), **res})
        print(f"A5/A6 {v} seed {s}: FID prior {fmt(res['fid_prior'])}, GMM {fmt(res['fid_gmm'])} "
              f"({time.perf_counter() - start:.0f}s)", flush=True)

    seeds = sorted({r["seed"] for r in results})
    versions = [v for v in BUG_ORDER if any(r["version"] == v for r in results)]
    sweep = sorted({r["version"] for r in results if r["version"].startswith("sweep_b")},
                   key=lambda v: float(v[len("sweep_b"):]))
    rows = []
    for v in versions + sweep:
        rr = [r for r in results if r["version"] == v]
        rows.append([f"`{v}`", span([r["fid_prior"] for r in rr]), span([r["fid_gmm"] for r in rr])])
    for kind in ("prior", "gmm"):
        panel([[out / "a5_images" / f"{kind}_{v}_seed{s}.png" for s in seeds] for v in versions],
              out / f"a5_{kind}_samples.png")
    md = ["# A5a + A6: sample quality from the prior and from a fitted Gaussian mixture", "",
          f"Feature classifier: small CNN trained {SETTINGS['classifier_epochs']} epochs on the E3 training split; "
          f"validation accuracy {val_acc:.4f}, test accuracy {test_acc:.4f}. FID on its 128-d features, "
          f"{n} samples against the 10,000 test images (lower is better). Real training images score "
          f"{floor_train:.2f}. Ranges are over seeds {seeds}.", "",
          table(["Model", "FID, samples from N(0, I)", "FID, samples from a 10-component GMM on the codes"], rows),
          "", "- `a5_prior_samples.png`, `a5_gmm_samples.png`: 64 samples per model; rows "
          + ", ".join(versions) + "; columns seeds."]
    write(out, "a5a_a6_gmm_fid", {"settings": SETTINGS, "classifier": {"val_accuracy": val_acc,
                                                                        "test_accuracy": test_acc},
                                  "fid_real_train": floor_train, "results": results,
                                  "seconds": time.perf_counter() - start}, "\n".join(md))


if __name__ == "__main__":
    main()
