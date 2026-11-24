"""Reproduce the anonymous scalar queries, unblind the estimates and export the sampler inputs."""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "phase2/extensions/diagnostic"), str(ROOT / "phase2/e3")]
import ddpm_behavior as training
from estimator import estimate

SEEDS = (45011, 45012, 45013, 45014, 45015, 45016)
# IDs and labels are owned by the challenge author. Only a callback and the
# supplied noise cross into the already frozen estimator.
CASES = {
    "J8": ("dose_positive_scaled", 0.017, 2.7, 0.0),
    "P3": ("archived_003", 0.03, 1.0, 0.0),
    "H6": ("constant_added", 0.0, 1.0, 0.41),
    "F9": ("opposite_halves", 0.0, 1.0, 0.0),
    "W1": ("archived_clean", 0.0, 1.0, 0.0),
    "T7": ("flat", None, 0.0, 0.3),
    "D4": ("dose_negative_shifted", -0.024, 0.6, 0.27),
    "V2": ("archived_001", 0.01, 1.0, 0.0),
    "B5": ("unseen_negative", -0.039, 1.0, 0.0),
    "R0": ("scaled_clean", 0.0, 5.2, 0.0),
}


def make_objective(label, eps, x0, times):
    family, offset, gain, extra = label
    if family.startswith("archived_"):
        version = {0.0: "canonical", 0.01: "bias_0.01", 0.03: "bias_0.03"}[offset]
        _, case, dose = training.arm(version)
        return lambda p: training.own_loss(case, dose, p, x0, eps, times)
    if family == "flat":
        return lambda p: p.sum() * 0.0 + extra
    target = eps + offset
    if family == "opposite_halves":
        pattern = torch.ones_like(eps) * 0.04
        pattern[..., ::2] *= -1
        target = eps + pattern
    return lambda p: gain * (p - target).square().mean() + extra


def other_checks(objective, eps, probe):
    p = probe.clone().requires_grad_()
    candidate = objective(p)
    ref = (p - eps).square().mean()
    grad = torch.autograd.grad(candidate, p)[0]
    ref_grad = torch.autograd.grad(ref, p)[0]
    # Independent gradient fit. The intercept and residual encode a uniform
    # shift and the part of the derivative the uniform-shift model cannot fit.
    diff = (p.detach() - eps).flatten()
    basis = torch.stack([diff, torch.ones_like(diff)], dim=1)
    measured = grad.flatten() * p.numel() / 2
    slope, intercept = torch.linalg.lstsq(basis, measured).solution
    fit_offset = float(-intercept / slope) if abs(float(slope)) > 1e-9 else None
    direct_pass = (torch.allclose(candidate, ref, atol=1e-8, rtol=1e-6) and
                   torch.allclose(grad, ref_grad, atol=1e-8, rtol=1e-6))
    return dict(single_point_pass=abs(float(objective(eps))) <= 1e-8,
                direct_reference_pass=bool(direct_pass), gradient_offset=fit_offset,
                gradient_fit_rms=float((basis @ torch.stack([slope, intercept])-measured).square().mean().sqrt()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    output = parser.parse_args().out
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        gen = torch.Generator().manual_seed(seed)
        eps, x0, probe = [torch.randn((4, 1, 28, 28), generator=gen, dtype=torch.float64) for _ in range(3)]
        times = torch.randint(1000, (len(eps),), generator=gen)
        for opaque_id, label in CASES.items():
            objective = make_objective(label, eps, x0, times)
            observed = estimate(objective, eps)
            rows.append(dict(id=opaque_id, seed=seed, **observed, **other_checks(objective, eps, probe)))
    # Reveal only after storing the estimator responses. The public mapping
    # makes the previously separated roles and the experiment reproducible.
    with (output / "anonymous_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for ident, (family, shift, _, _) in CASES.items():
        matched = [r for r in rows if r["id"] == ident]
        observed = [r["estimate"] for r in matched if r["status"] == "ok"]
        summary.append(dict(id=ident, family=family, true_projection=shift, seeds=len(matched),
                            median_estimate=statistics.median(observed) if observed else None,
                            max_abs_error=max(abs(v-shift) for v in observed) if observed and shift is not None else None,
                            abstentions=len(matched)-len(observed),
                            single_point_passes=sum(r["single_point_pass"] for r in matched),
                            direct_reference_passes=sum(r["direct_reference_pass"] for r in matched)))
    (output / "revealed.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    offsets = {str(s["true_projection"]):s["median_estimate"] for s in summary if s["family"] in ("archived_001","archived_003")}
    digest = hashlib.sha256((output / "anonymous_results.csv").read_bytes()).hexdigest()
    payload = dict(source="Native E3 training loss, median of six float64 estimates", unit="epsilon",
                   estimates_commit="ecd43a7", sampling_estimates=offsets, anonymous_csv_sha256=digest)
    (output / "sampling_estimates.json").write_bytes((json.dumps(payload, indent=2)+"\n").encode("utf-8"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
