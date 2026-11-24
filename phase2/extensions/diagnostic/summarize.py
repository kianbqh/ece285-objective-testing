"""Check the upstream run's completeness and rebuild its summary using the standard library."""
import argparse
import json
import math
import pathlib

from upstream import BASE, DOSES, PIN, SEEDS, VERSIONS


def short_range(values):
    lo, hi = min(values), max(values)
    if max(abs(lo), abs(hi)) < 1e-12:
        return "0 (within 1e-12)"
    if hi - lo < 1e-10:
        return f"{(lo + hi) / 2:.6g}"
    return f"{lo:.5g} to {hi:.5g}"


def summarize(directory):
    manifest = json.loads(BASE.read_text(encoding="utf-8"))["lucidrains"]
    expected = {"clean": 0.0, "target_bias": 0.1, **DOSES}
    if {p.stem for p in directory.glob("*.json")} != set(VERSIONS):
        raise RuntimeError("Expected exactly one JSON worker record for each version")
    summaries = []
    for version in VERSIONS:
        packet = json.loads((directory / f"{version}.json").read_text(encoding="utf-8"))
        rows = packet["records"]
        provenance = packet["source"]
        if ([r["seed"] for r in rows] != list(SEEDS) or any(r["version"] != version for r in rows)
                or packet["version"] != version or provenance["commit"] != PIN):
            raise ValueError(f"Record identity or seed problem in {version}")
        base = "clean" if version in DOSES else version
        known = manifest["versions"][base]["file_sha256"]
        if provenance["base_sha256"] != known or provenance["base_version"] != base:
            raise ValueError(f"Recorded base source mismatch in {version}")
        if version not in DOSES and provenance["used_sha256"] != known:
            raise ValueError(f"Recorded upstream source mismatch in {version}")
        for row in rows:
            s = row["three_point"]
            left, centre, right = (s[k] for k in ("loss_minus", "loss_zero", "loss_plus"))
            curvature = left + right - 2 * centre
            if s["status"] != "ok" or curvature <= s["curvature_floor"]:
                raise RuntimeError(f"Unresolved estimate in this archived run: {version}/{row['seed']}")
            b = 0.5 * s["h"] * (left - right) / curvature
            if not math.isclose(b, s["estimate"], rel_tol=1e-11, abs_tol=1e-12):
                raise ValueError(f"Estimate does not match archived scalar losses in {version}/{row['seed']}")
        estimates = [r["three_point"]["estimate"] for r in rows]
        numeric_gradient = [r["gradient_fit"]["target_offset"] for r in rows
                            if r["gradient_fit"]["target_offset"] is not None]
        summaries.append({
            "version": version, "n": len(rows), "expected_uniform_target": expected.get(version),
            "estimates": estimates, "projection_flags": sum(r["projection_nonzero"] for r in rows),
            "single_flags": sum(r["single_point_flag"] for r in rows),
            "m_flags": sum(r["mathematical_reference"]["status"] == "fail" for r in rows),
            "gradient": short_range(numeric_gradient) if numeric_gradient else rows[0]["gradient_fit"]["status"],
        })
    return summaries


def markdown(summaries):
    errors = [abs(b - s["expected_uniform_target"]) for s in summaries
              if s["expected_uniform_target"] is not None for b in s["estimates"]]
    lines = [
        "# Three scalar loss queries on a pinned diffusion library",
        "",
        "Seventy float64 CPU probes used 10 fixed CIFAR-10 minibatches for each of seven upstream source versions. "
        "All versions went through the native public forward and its training objective. Each scalar evaluation "
        "overrode the U-Net prediction with a known tensor. The mathematical reference and gradient regression "
        "instead used the ordinary U-Net output.",
        "",
        "| Source version | Three-point projected shift (range) | Shift flag | Zero-loss flag | Math reference flag | Gradient fit, signed offset or status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        lines.append(f"| {s['version']} | {short_range(s['estimates'])} | {s['projection_flags']}/{s['n']} "
                     f"| {s['single_flags']}/{s['n']} | {s['m_flags']}/{s['n']} | {s['gradient']} |")
    lines.extend([
        "",
        f"Across the clean and three prespecified uniform-target conditions, the largest absolute error "
        f"in the three-point estimate was {max(errors):.3g} ({len(errors)} probes).",
        "",
        "The scalar shift flag uses |estimate| > 1e-6. The one-query baseline flags |loss at the true noise| > 1e-7. "
        "The same central measurement was reused for this baseline. The mathematical reference compares the declared "
        "epsilon-MSE value and parameter gradients with the independently evaluated reference. The regression fits "
        "coefficients of prediction, noise, clean image and a constant to the output gradient. A signed offset is "
        "reported only when coefficients and residual support a unit-scale, epsilon-target model.",
        "",
        "The x0-target row measures a batch-specific projection of x0 minus noise onto the uniform direction. "
        "Its number is not a uniform target-bias diagnosis. Pixel summation and output detachment preserve the "
        "scalar minimum under output replacement. The independent reference flags both. These are counterexamples "
        "to using a zero projected shift as evidence that a training objective is correct.",
        "",
        "The clean and four E2 variants were validated against the archived source digests. The signed-dose extensions "
        "used the pinned clean source with a single replacement in the noise-target assignment. "
        "Every worker record contains the import identity, digests, three queried values and ordinary-forward decisions. "
        "The separate blinded local challenge supplies the sampling corrections.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--write", type=pathlib.Path, help="Save the regenerated Markdown table")
    args = parser.parse_args()
    summary = markdown(summarize(args.directory))
    if args.write:
        args.write.write_text(summary, encoding="utf-8")
    else:
        print(summary)
