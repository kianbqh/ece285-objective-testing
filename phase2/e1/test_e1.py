"""CPU smoke tests for E1. Synthetic images, one seed, implementation A.

    python -m pytest phase2/e1/test_e1.py -q

These check that every catalog variant reproduces its Table 1 prediction on a
synthetic batch. They do not replace the CUDA run on real data.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import predictions as pred  # noqa: E402
import rules  # noqa: E402
import run_e1  # noqa: E402

CPU = torch.device("cpu")


def _synthetic(family: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    shape = (200, 1, 28, 28) if family == "vae" else (200, 3, 32, 32)
    return torch.rand(shape, generator=g)


def test_predictions_cover_catalog():
    for family, groups in pred.CATALOG.items():
        for case in groups["correct"] + groups["incorrect"]:
            assert set(pred.PREDICTED[(family, case)]) == set(pred.METHODS)


@pytest.mark.parametrize("family,case,label", [
    (f, c, lab) for f in pred.CATALOG for lab in ("correct", "incorrect") for c in pred.CATALOG[f][lab]
])
def test_variant_matches_prediction(family, case, label):
    row = run_e1.evaluate(family, "a", case, label, 17, _synthetic(family), CPU)
    expected = pred.PREDICTED[(family, case)]
    observed = {m: run_e1.status_of(row, m) for m in pred.METHODS}
    assert observed == expected


def test_aggregate():
    assert rules.aggregate(["pass", "not_applicable"]) == "pass"
    assert rules.aggregate(["insufficient_evidence", "pass"]) == "pass_with_gaps"
    assert rules.aggregate(["insufficient_evidence", "fail"]) == "fail"
    assert rules.aggregate(["not_applicable"]) == "not_applicable"
