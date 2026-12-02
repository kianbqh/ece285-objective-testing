"""Estimate the center of a squared loss along the uniform noise-offset direction."""
from __future__ import annotations

import math

import torch


def estimate(evaluate, eps, h=0.05):
    """Query a scalar loss exactly three times, using the supplied noise as origin.

    The reported center is the projection onto the all-ones direction. Other
    components of the target error and the training gradient are unobserved.
    """
    if not math.isfinite(h) or h <= 0:
        raise ValueError("h must be positive and finite")
    if not torch.is_floating_point(eps) or eps.numel() == 0:
        raise ValueError("eps must be a nonempty floating tensor")
    values = []
    unit_roundoff = 0.0
    for displacement in (-h, 0.0, h):
        loss = evaluate(eps + displacement)
        if loss.ndim != 0 or not torch.is_floating_point(loss):
            raise ValueError("evaluate must return a floating scalar tensor")
        values.append(float(loss.detach()))
        unit_roundoff = max(unit_roundoff, torch.finfo(loss.dtype).eps)
    left, center, right = values
    result = {
        "estimate": None, "status": "nonfinite", "h": h,
        "loss_minus": left, "loss_zero": center, "loss_plus": right,
        "curvature": None, "curvature_floor": None,
    }
    if not all(math.isfinite(value) for value in values):
        return result
    curvature = (right - center) + (left - center)
    floor = 32.0 * unit_roundoff * max(abs(value) for value in values)
    result.update(curvature=curvature, curvature_floor=floor)
    if curvature <= floor:
        result["status"] = "insufficient_curvature"
        return result
    offset = (h / 2.0) * ((left - right) / curvature)
    if math.isfinite(offset):
        result.update(estimate=offset, status="ok")
    return result
