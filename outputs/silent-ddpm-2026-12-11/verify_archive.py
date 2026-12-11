"""Verify the two December 11 blind cases offline with the Python standard library.

Run python outputs/silent-ddpm-2026-12-11/verify_archive.py from a checkout.
For full model reruns, use the upstream restoration instructions in README.md.
"""
import hashlib
import json
from pathlib import Path

from compare_runs import collect

HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE / relative).read_bytes())


def check_file(relative, expected):
    if hashlib.sha256((HERE / relative).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Archive hash differs: {relative}")


def main():
    protocol = read("01-lock.json")
    check_file("01-protocol.md", protocol["sha256"])
    for filename, field in (("02-config-lock.json", "input_sha256"),
                            ("04-discovery-lock.json", "evidence_sha256"),
                            ("05-pre-reveal-verdict.json", "evidence_sha256")):
        for name, digest in read(filename)[field].items():
            check_file(name, digest)
    primary = read("target-commitment.json")
    check_file("target-reveal.json", primary["answer_sha256"])
    for label, digest in primary["tree_manifests_sha256"].items():
        check_file(f"target-tree-{label}.json", digest)
    revealed = read("reveal-verification.json")
    check_file(revealed["blind_verdict"], revealed["verdict_sha256"])

    metrics = read("05-all-metrics.json")
    if [r["seed"] for r in metrics] != [109, 227, 463]:
        raise ValueError("Unexpected primary seed set")
    for archived in metrics:
        run = collect(archived["seed"])
        for field in ("distance_A", "distance_B", "worse", "paired", "tail_losses_close",
                      "quality_gap_at_least_20pct"):
            if run[field] != archived[field]:
                raise ValueError(f"Recomputed {field} differs at seed {run['seed']}")
        for field in ("loss_A", "loss_B"):
            if run[field]["updates"] != 2000 or not run[field]["stable"]:
                raise ValueError(f"Incomplete or unstable loss trace at seed {run['seed']}")

    secondary = Path("second-case")
    check_file(secondary / "key.json", read(secondary / "commitment.json")["commitment_sha256"])
    for name, digest in read(secondary / "source-verification.json")["verified_hashes"].items():
        check_file(secondary / name, digest)
    toy = read(secondary / "toy-results.json")
    if set(toy) != {f"{label}-{seed}" for label in "AB" for seed in (17,29,43)}:
        raise ValueError("Unexpected sampler seed set")
    for seed in (17, 29, 43):
        a, b = (toy[f"{label}-{seed}"] for label in "AB")
        train_a, train_b = a["training"], b["training"]
        if (len(train_a["native_losses"]) != 300 or train_a["native_losses"] != train_b["native_losses"]
                or train_a["weights_sha256"] != train_b["weights_sha256"]):
            raise ValueError(f"Sampler case training mismatch at seed {seed}")
        for predictor in ("oracle", "trained"):
            if b[predictor]["W1"] - a[predictor]["W1"] <= .02:
                raise ValueError(f"Sampler result differs at seed {seed}, predictor {predictor}")
    print("Both identity commitments and sealed records verified; six paired MNIST runs and "
          "three paired sampler training traces checked.")


if __name__ == "__main__":
    main()
