"""Compare the adapter with the untouched clean BetaVAE using the same native random draw."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("reconstruction", ["mse", "bce"])
def test_pythae_replay_matches_native_forward(monkeypatch, reconstruction):
    here = Path(__file__).resolve().parent
    source = here / "targets" / "pythae" / "clean" / "src"
    if not source.is_dir():
        pytest.skip("Prepare the pinned Pythae sources to run this integration test")
    for path in (here.parent / "e1", here, source):
        monkeypatch.syspath_prepend(str(path))
    from adapters.pythae import Adapter

    x = torch.rand((4, 1, 28, 28), dtype=torch.float64, generator=torch.Generator().manual_seed(12))
    noise = torch.randn((4, 8), dtype=x.dtype, generator=torch.Generator().manual_seed(23))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(34)
        adapter = Adapter()
        adapter.setup(34, x, noise, {"latent_dim": 8, "reconstruction_loss": reconstruction})
        torch.manual_seed(23)
        native = adapter.model({"data": x})
        rng_after_native = torch.get_rng_state()
        adapter.forward_at_beta(1.3)
        replay = adapter.candidate()

        assert adapter.model.beta == adapter.declared_beta == 0.7
        assert torch.equal(torch.get_rng_state(), rng_after_native)
        assert torch.equal(native.loss, replay["loss"])
        assert torch.equal(native.recon_x, replay["outputs"]["recon"])
        assert torch.equal(native.z, replay["outputs"]["mu"] + noise * (0.5 * replay["outputs"]["logvar"]).exp())
        torch.testing.assert_close(adapter.reference_loss(replay["outputs"]), native.loss)
