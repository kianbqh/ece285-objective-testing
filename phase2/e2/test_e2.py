"""Tests for the E2 runner, using the local catalog behind the adapter interface (no external library needed).

    python -m pytest phase2/e2/test_e2.py -q

If the runner and the interface are right, the local implementations seen through an adapter give the E1
verdicts of Table 1. This fixture is not a template for the Pythae and lucidrains adapters, which wrap a
different library and are written during the timed sessions.
"""
from __future__ import annotations

import pathlib
import sys

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_e2  # noqa: E402
from adapter_api import DDPMAdapter, VAEAdapter  # noqa: E402
from common import ddpm, pred, ref, vae  # noqa: E402


class LocalVAE(VAEAdapter):
    def __init__(self, case):
        self.case = case

    def setup(self, seed, x, noise, settings):
        self.model = vae.build_model("a").to(dtype=x.dtype)
        vae.configure_case(self.model, self.case)
        self.x, self.noise = x, noise

    def parameters(self):
        return list(self.model.parameters())

    def forward_at_beta(self, beta):
        return vae.candidate_loss(self.model, self.x, self.noise, self.case, beta=beta)

    def encoder_parameters(self):
        return vae.encoder_parameters(self.model)

    def decoder_parameters(self):
        return vae.decoder_parameters(self.model)

    def candidate(self):
        return self.forward_at_beta(self.declared_beta)

    def reference_loss(self, outputs):
        return ref.vae_reference_loss(outputs, self.x, self.declared_beta)


class LocalDDPM(DDPMAdapter):
    def __init__(self, case):
        self.case = case

    def setup(self, seed, x0, noise, t, settings):
        self.model = ddpm.build_model("a").to(dtype=x0.dtype)

    def parameters(self):
        return list(self.model.parameters())

    def candidate_call(self, x0, noise, t):
        return ddpm.candidate_loss(self.model, x0, noise, t, self.case)

    def declared_weights(self, t):
        return torch.ones(t.shape[0], dtype=torch.float64)

    def reference_loss(self, prediction, noise, t):
        return ref.ddpm_reference_loss(prediction, noise, t, self.declared_weights(t))


def synthetic(family):
    g = torch.Generator().manual_seed(2)
    return torch.rand((40, 1, 28, 28) if family == "vae" else (40, 3, 32, 32), generator=g)


@pytest.mark.parametrize("family,adapter", [("vae", LocalVAE), ("ddpm", LocalDDPM)])
def test_runner_reproduces_e1_verdicts(family, adapter):
    ds = synthetic(family)
    settings = {"latent_dim": vae.LATENT_DIM} if family == "vae" else {}
    for version in run_e2.VERSIONS[family]:
        case = "canonical" if version == "clean" else version
        row = run_e2.probe(adapter(case), family, run_e2.SEED_BASE, ds, settings)
        assert row["status"] == "complete"
        for check in run_e2.CHECKS:
            assert row[check]["status"] == pred.PREDICTED[(family, case)][check], (version, check, row[check])


def test_prepared_injections_change_one_line_each():
    import prepare_targets
    for name, spec in prepare_targets.TARGETS.items():
        for version, (old, new) in prepare_targets.replacements(spec).items():
            assert old != new
            changed = [a for a, b in zip(old.splitlines(), new.splitlines()) if a != b]
            assert len(changed) == 1, (name, version)
