"""CPU smoke tests for the follow-up experiments, on synthetic images (no dataset needed).

    python -m pytest phase2/followup/test_followup.py -q
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ablation  # noqa: E402
import baselines  # noqa: E402
import common  # noqa: E402
import diagnose  # noqa: E402
import floor  # noqa: E402
import gmm_fid  # noqa: E402


def synthetic(family):
    g = torch.Generator().manual_seed(1)
    shape = (60, 1, 28, 28) if family == "vae" else (60, 3, 32, 32)
    return torch.rand(shape, generator=g)


@pytest.mark.parametrize("family", common.FAMILIES)
def test_diagnosis_labels_every_variant(family):
    ds = synthetic(family)
    for impl in common.IMPLEMENTATIONS:
        for case in common.cases(family):
            p = common.probe(family, impl, case, 5, ds)
            d = diagnose.diagnose_vae(p) if family == "vae" else diagnose.diagnose_ddpm(p)
            assert d["label"] == diagnose.truth(family, case), (impl, case, d)


def test_diagnosis_text_names_the_term():
    ds = synthetic("vae")
    d = diagnose.diagnose_vae(common.probe("vae", "a", "kl_omitted", 5, ds))
    assert diagnose.describe("vae", d["label"], d["coefficients"]) == "KL weight 0 (declared 0.7)"
    ds = synthetic("ddpm")
    d = diagnose.diagnose_ddpm(common.probe("ddpm", "a", "target_x0", 5, ds))
    assert diagnose.describe("ddpm", d["label"], d["coefficients"]) == "target = 1 x0 (declared eps)"


def test_generic_baselines_catch_the_detach_bugs_only_by_params_change():
    for family, bug in (("vae", "detach_recon"), ("ddpm", "detach_pred")):
        ds = synthetic(family)
        assert baselines.params_change(common.probe(family, "a", bug, 5, ds, dtype="float32"))["status"] == "fail"
        assert baselines.params_change(common.probe(family, "a", "canonical", 5, ds, dtype="float32"))["status"] == "pass"
    assert baselines.init_loss(common.probe("ddpm", "a", "reduction_sum", 5, synthetic("ddpm"),
                                            dtype="float32"))["status"] == "fail"


def test_weak_mutants_are_silent_at_zero_and_caught_when_large():
    for family, kind in (("vae", "kl_weight"), ("ddpm", "target_mix")):
        ds = synthetic(family)
        tol = common.TOLERANCES["float64"]
        zero = floor.checks(common.probe(family, "a", "canonical", 5, ds), kind, 0.0, tol)
        big = floor.checks(common.probe(family, "a", "canonical", 5, ds), kind, 0.1, tol)
        assert zero["M"] == "pass" and zero["C1"] == "pass"
        assert big["M"] == "fail" and big["C1"] == "fail"
    # Proposition 1(c): a beta-independent error is invisible to C1 but not to M.
    res = floor.checks(common.probe("vae", "a", "canonical", 5, synthetic("vae")), "recon_weight", 0.1,
                       common.TOLERANCES["float64"])
    assert res["M"] == "fail" and res["C1"] == "pass"


def test_gmm_and_fid():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-5, 1, (500, 2)), rng.normal(5, 1, (500, 2))])
    w, mean, cov = gmm_fid.fit_gmm(x, 2, 0, 200)
    assert sorted(np.round(mean[:, 0]).tolist()) == [-5.0, 5.0]
    s = gmm_fid.sample_gmm((w, mean, cov), 2000, 1)
    assert abs(s[:, 0].mean()) < 0.5
    f = rng.normal(size=(3000, 4))
    assert gmm_fid.fid(gmm_fid.stats(f), gmm_fid.stats(f)) < 1e-8
    assert gmm_fid.fid(gmm_fid.stats(f), gmm_fid.stats(f + 1)) == pytest.approx(4.0, rel=1e-6)


def test_ablation_on_fabricated_rows(tmp_path):
    rows = []
    for family in common.FAMILIES:
        for case in common.cases(family):
            r = {"family": family, "case": case, "status": "complete"}
            for check in ablation.CHECKS:
                r[check] = {"status": common.pred.PREDICTED[(family, case)][check]}
            rows.append(r)
    path = tmp_path / "e1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    ablation.main(["--out", str(tmp_path / "out"), "--e1", str(path), "--sweep"])
    out = json.loads((tmp_path / "out" / "a1_ablation.json").read_text())
    assert out["minimal_with_m"]["covered"] == 8
    assert [["m_reference"]] == [list(s) for s in out["minimal_with_m"]["sets"]]
    # Without M, target_bias is the one bug nothing else catches (Proposition 2).
    assert out["minimal_without_m"]["covered"] == 7
    assert out["minimal_without_m"]["missed"] == ["ddpm target_bias"]


def test_real_bug_replay_flags_bugs_and_passes_the_control():
    import realbugs
    ds = synthetic("vae")
    p = lambda: common.probe("vae", "a", "canonical", 5, ds)
    control = realbugs.checks(p(), "examples_issue298")
    assert control["m_reference"] == "pass" and control["c1"] == "pass"
    bug = realbugs.checks(p(), "examples_issue290")
    assert bug["m_reference"] == "fail" and bug["c1"] == "fail"
    assert bug["b_K"] / bug["a_R"] == pytest.approx(784 / common.vae.LATENT_DIM, rel=1e-6)
