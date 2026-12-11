"""Independent numerical references for blind DDPM checks.

Uses the forward process and the declared prediction parameterization only.
No package-specific defaults, candidate code, or repository history are used.
Use t=0 for the first noise injection. Tensor references use float64 on CPU.
"""
import math

import torch


def _tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cpu")


def _pair(a, b):
    a, b = _tensor(a), _tensor(b)
    if a.shape != b.shape or a.ndim < 1 or a.numel() == 0:
        raise ValueError("Expected two nonempty tensors with identical batched shapes")
    return a, b


def linear_betas(steps, beta_start, beta_end):
    """Linear, inclusive endpoints. Pass the intended schedule explicitly."""
    if steps < 1 or not (0 < beta_start <= beta_end < 1):
        raise ValueError("Invalid linear schedule")
    return torch.linspace(beta_start, beta_end, steps, dtype=torch.float64)


def cosine_betas(steps, offset=0.008, max_beta=0.999):
    """Discretize the squared-cosine cumulative alpha curve at bin edges."""
    if steps < 1 or offset < 0 or not 0 < max_beta < 1:
        raise ValueError("Invalid cosine schedule")
    edges = torch.arange(steps + 1, dtype=torch.float64) / steps
    cumulative = torch.cos(math.pi / 2 * (edges + offset) / (1 + offset)).square()
    return (1 - cumulative[1:] / cumulative[:-1]).clamp(max=max_beta)


def coefficients(betas, t, data):
    """Return signal and noise coefficients of shape [B, 1, ...]."""
    betas, data = _tensor(betas), _tensor(data)
    if betas.ndim != 1 or not betas.numel() or not ((betas > 0) & (betas < 1)).all():
        raise ValueError("Beta must be a nonempty vector in (0,1)")
    t = torch.as_tensor(t, device="cpu")
    if t.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("Timesteps must be integers")
    if t.ndim == 0:
        t = t.expand(data.shape[0])
    if t.shape != (data.shape[0],) or (t < 0).any() or (t >= len(betas)).any():
        raise ValueError("Expected one in-range time index per example")
    cumulative = torch.cumprod(1 - betas, dim=0)[t.long()]
    shape = (data.shape[0],) + (1,) * (data.ndim - 1)
    return cumulative.sqrt().reshape(shape), (1 - cumulative).sqrt().reshape(shape)


def q_sample(betas, x0, t, eps):
    x0, eps = _pair(x0, eps)
    a, s = coefficients(betas, t, x0)
    return a * x0 + s * eps


def target(kind, betas, x0, t, eps):
    x0, eps = _pair(x0, eps)
    if kind in ("epsilon", "eps", "noise"):
        return eps
    if kind in ("x0", "sample", "x_start"):
        return x0
    if kind in ("v", "velocity", "v_prediction"):
        a, s = coefficients(betas, t, x0)
        return a * eps - s * x0
    raise ValueError(f"Unknown prediction parameterization: {kind}")


def mse_per_example(pred, y):
    pred, y = _pair(pred, y)
    return (pred - y).flatten(start_dim=1).square().mean(1) if pred.ndim > 1 else (pred - y).square()


def output_gradient(pred, y, sample_weights=None):
    """Gradient of sum_i w_i * per-example MSE; use w_i=1/B for batch mean."""
    pred, y = _pair(pred, y)
    if sample_weights is None:
        sample_weights = torch.ones(pred.shape[0], dtype=torch.float64)
    weights = _tensor(sample_weights)
    if weights.shape != (pred.shape[0],):
        raise ValueError("Expected one multiplier per example")
    broadcast = (pred.shape[0],) + (1,) * (pred.ndim - 1)
    return 2 * (pred - y) * weights.reshape(broadcast) / pred[0].numel()


def selfcheck():
    # alpha_bar = (16/25, 9/25); both square-root pairs are Pythagorean.
    betas = [9 / 25, 7 / 16]
    x = torch.tensor([[[[5., -1.]]], [[[2., 3.]]]], dtype=torch.float64)
    e = torch.tensor([[[[-2., 1.]]], [[[1., -2.]]]], dtype=torch.float64)
    t = [0, 1]
    check = torch.testing.assert_close
    check(q_sample(betas, x, t, e), _tensor([[[[2.8, -.2]]], [[[2., .2]]]]))
    check(target("v_prediction", betas, x, t, e), _tensor([[[[-4.6, 1.4]]], [[[-1., -3.6]]]]))
    check(target("epsilon", betas, x, t, e), e)
    check(target("x0", betas, x, t, e), x)
    check(q_sample(betas, x, 0, e), .8 * x + .6 * e)
    p = torch.zeros_like(x, requires_grad=True)
    check(mse_per_example(p, e), _tensor([2.5, 2.5]))
    weights = _tensor([2., .5])
    actual_grad = torch.autograd.grad((weights * mse_per_example(p, e)).sum(), p)[0]
    check(actual_grad, _tensor([[[[4., -2.]]], [[[-.5, 1.]]]]))
    check(output_gradient(p, e, weights), actual_grad)
    check(output_gradient(p, e + .25, weights) - actual_grad,
          weights[:, None, None, None].expand_as(p) * -.25)
    check(linear_betas(3, .01, .03), _tensor([.01,.02,.03]))
    check(cosine_betas(2, offset=0, max_beta=.999), _tensor([.5,.999]))
    print("Hand-derived two-timestep mixtures, three target types, weighted gradients and both schedules pass.")


if __name__ == "__main__":
    selfcheck()
