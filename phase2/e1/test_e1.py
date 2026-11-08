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
import vae_models as vae  # noqa: E402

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


# ---------------------------------------------------------------- sweep pieces

from dataclasses import replace  # noqa: E402

import checkpoints as ckpt  # noqa: E402
import sweep_e1  # noqa: E402

RULE_KEYS = ("decoder_rule", "encoder_rule", "ddpm_rule")


def _assert_rescore_reproduces(row):
    for key in RULE_KEYS:
        rec = row.get(key)
        if rec and "residual_l2" in rec:
            raw, powered = rules.rescore(rec, rec["atol"], rec["rtol"])
            assert (raw, powered) == (rec["raw_status"], rec["status"]), key


@pytest.mark.parametrize("family,case", [("vae", "kl_omitted"), ("vae", "detach_recon"),
                                         ("ddpm", "target_bias"), ("ddpm", "detach_pred")])
def test_rescore_matches_runtime_status(family, case):
    label = "correct" if case in pred.CATALOG[family]["correct"] else "incorrect"
    row = run_e1.evaluate(family, "b", case, label, 29, _synthetic(family), CPU,
                          replace(sweep_e1.BASE, gradcheck=False))
    assert row["status"] == "complete"
    _assert_rescore_reproduces(row)
    assert set(row["m_reference"]["tolerance_grid"]) == {f"{a:g},{r:g}" for a, r in run_e1.M_TOLERANCE_GRID}


@pytest.mark.parametrize("family", ["vae", "ddpm"])
def test_sweep_conditions_run(family):
    """One probe of every L3/L4 condition runs without execution failures."""
    for sub in ("L3", "L4"):
        for name, cfg in sweep_e1.conditions(sub, family):
            row = run_e1.evaluate(family, "a", "canonical", "correct", 31, _synthetic(family), CPU, cfg)
            assert row["status"] == "complete", (sub, name)
            for m in pred.METHODS:
                assert run_e1.status_of(row, m) != "execution_failure", (sub, name, m)
            _assert_rescore_reproduces(row)


@pytest.mark.parametrize("impl", ["a", "b"])
def test_forced_prior_removes_encoder_rule_power(impl):
    torch.manual_seed(0)
    state = ckpt.forced_prior(vae.build_model(impl).state_dict(), impl)
    cfg = replace(sweep_e1.BASE, gradcheck=False, state="forced_prior")
    ds = _synthetic("vae")
    for case, expected in (("canonical", "insufficient_evidence"), ("kl_omitted", "insufficient_evidence"),
                           ("beta_all", "fail")):
        label = "correct" if case == "canonical" else "incorrect"
        row = run_e1.evaluate("vae", impl, case, label, 17, ds, CPU, cfg, state)
        assert row["encoder_rule"]["status"] == expected, case


def test_job_counts():
    n = sum(1 for _ in sweep_e1.jobs(sweep_e1.SUBS, 1.0, run_e1.FAMILIES, run_e1.IMPLEMENTATIONS))
    # L1 1600 + L2 (5 vae + 4 ddpm states) 1440 + L3 (8 vae + 10 ddpm) 2880 + L4 1920
    assert n == 7840
