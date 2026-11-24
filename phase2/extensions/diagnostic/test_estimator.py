import math
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from estimator import estimate


@pytest.mark.parametrize("shift", [-0.031, 0.0, 0.0125])
def test_three_scalar_queries_recover_scaled_shift(shift):
    noise = torch.tensor([[-0.9, 0.2], [0.7, 1.1]], dtype=torch.float64)
    seen = []

    def objective(pred):
        seen.append(pred.clone())
        return 0.7 + 3.2 * ((pred - (noise + shift)).square() * noise.abs()).mean()

    result = estimate(objective, noise)
    assert result["status"] == "ok"
    assert result["estimate"] == pytest.approx(shift, abs=1e-12)
    torch.testing.assert_close(torch.stack(seen), torch.stack((noise - 0.05, noise, noise + 0.05)))


def test_zero_mean_target_and_differentiability_boundary():
    noise = torch.tensor([0.5, -0.2], dtype=torch.float64)
    errors = torch.tensor([0.1, -0.1], dtype=torch.float64)
    spatial = estimate(lambda pred: (pred - noise - errors).square().mean(), noise)
    detached = estimate(lambda pred: (pred.detach() - noise).square().mean(), noise)
    assert abs(spatial["estimate"]) < 1e-12
    assert spatial["loss_zero"] > 0.0
    assert abs(detached["estimate"]) < 1e-12
    assert detached["loss_zero"] == 0.0


@pytest.mark.parametrize("value,status", [(1.0, "insufficient_curvature"), (math.nan, "nonfinite")])
def test_unidentifiable_centers(value, status):
    noise = torch.zeros(2)
    result = estimate(lambda _: torch.tensor(value), noise)
    assert result["status"] == status
    assert result["estimate"] is None
