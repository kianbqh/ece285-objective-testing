"""CPU smoke tests for E3: pairing, evaluator, and an end-to-end run on synthetic images.

    python -m pytest phase2/e3/test_e3.py -q
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_e3  # noqa: E402
import summarize_e3  # noqa: E402

vae = run_e3.vae


def synthetic(n, seed):
    return torch.rand(n, 1, 28, 28, generator=torch.Generator().manual_seed(seed))


def test_split_is_fixed_and_disjoint():
    a_train, a_val = run_e3.split_ids()
    b_train, b_val = run_e3.split_ids()
    assert torch.equal(a_train, b_train) and torch.equal(a_val, b_val)
    assert len(a_train) == 55000 and len(a_val) == 5000
    assert len(set(a_train.tolist()) | set(a_val.tolist())) == 60000


def test_versions_share_initial_parameters_and_streams():
    device = torch.device("cpu")
    a = run_e3.build(17, "canonical", device)
    b = run_e3.build(17, "kl_omitted", device)
    c = run_e3.build(29, "canonical", device)
    assert run_e3.parameter_digest(a) == run_e3.parameter_digest(b)
    assert run_e3.parameter_digest(a) != run_e3.parameter_digest(c)
    (o1, n1), (o2, n2) = run_e3.streams(17), run_e3.streams(17)
    assert torch.equal(torch.randint(100, (64,), generator=o1), torch.randint(100, (64,), generator=o2))
    assert torch.equal(torch.randn(64, 8, generator=n1), torch.randn(64, 8, generator=n2))


def test_versions_differ_only_in_kl_term():
    device = torch.device("cpu")
    model = run_e3.build(17, "canonical", device)
    x = synthetic(16, 1)
    noise = torch.randn(16, vae.LATENT_DIM, generator=torch.Generator().manual_seed(2))
    out = model(x, noise)
    full = vae.objective_from_outputs(out, x, "canonical", beta=0.7)
    omitted = vae.objective_from_outputs(out, x, "kl_omitted", beta=0.7)
    # The evaluator's R and K terms must reproduce the declared objective on the same draw.
    r = run_e3.bernoulli_nll(out["logits"], x).mean()
    k = 0.5 * (out["mu"].square() + out["logvar"].exp() - 1 - out["logvar"]).sum(1).mean()
    assert math.isclose(float(omitted), float(r), rel_tol=1e-5)
    assert math.isclose(float(full), float(r + 0.7 * k), rel_tol=1e-5)


def test_evaluator_is_deterministic_and_prior_matched_codes_score_zero():
    device = torch.device("cpu")
    model = run_e3.build(17, "canonical", device)
    x = synthetic(40, 3)
    assert run_e3.evaluate(model, x, device, batch=16) == run_e3.evaluate(model, x, device, batch=16)
    # Posterior heads zeroed: q(z|x) = N(0, I) for every x, so K = 0 and the posterior std is 1.
    with torch.no_grad():
        for head in (model.encoder.mean, model.encoder.log_variance):
            head.weight.zero_()
            head.bias.zero_()
    m = run_e3.evaluate(model, x, device, batch=16)
    assert m["K"] == 0.0 and m["active_units"] == 0
    assert m["code_mean_l2"] == 0.0 and m["posterior_std_mean"] == 1.0
    assert abs(m["aggregate_gauss_kl_to_prior"]) < 1e-12
    assert math.isclose(m["declared_objective"], m["R"])


def test_end_to_end_tiny_run(tmp_path, monkeypatch):
    monkeypatch.setitem(run_e3.CONFIG, "train_size", 200)
    monkeypatch.setitem(run_e3.CONFIG, "val_size", 50)
    monkeypatch.setitem(run_e3.CONFIG, "trend_val_images", 20)
    monkeypatch.setitem(run_e3.CONFIG, "eval_every", 3)
    monkeypatch.setattr(run_e3, "load_mnist", lambda root: (synthetic(300, 4), synthetic(60, 5)))
    args = run_e3.parse_args(["--run-id", "tiny", "--device", "cpu", "--steps", "5", "--seeds", "17", "29",
                              "--out-root", str(tmp_path)])
    out = run_e3.run(args)
    runs = json.loads((out / "e3_runs.json").read_text())
    assert len(runs) == 4
    assert [h["step"] for h in runs[0]["history"]] == [3, 5]
    assert json.loads((out / "COMPLETED.json").read_text())["same_initial_parameters_per_seed"] == {"17": True,
                                                                                                    "29": True}
    for r in runs:
        assert r["final_test"]["images"] == 60 and r["final_val"]["images"] == 50
        assert (out / "checkpoints" / f"{r['version']}_seed{r['seed']}.pt").exists()
    # Same init, same data and noise: the two versions differ after training only through the KL term.
    assert runs[0]["final_test"]["R"] != runs[1]["final_test"]["R"]
    with pytest.raises(FileExistsError):
        run_e3.run(args)

    summarize_e3.main(out)
    summary = json.loads((out / "e3_summary.json").read_text())
    assert summary["seeds"] == [17, 29]
    for name in ("e3_report.md", "e3_curves.png", "e3_curves.pdf", "e3_prior_samples.png", "e3_reconstructions.png"):
        assert (out / name).exists()
