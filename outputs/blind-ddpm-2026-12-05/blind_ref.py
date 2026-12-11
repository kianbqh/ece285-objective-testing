"""Independent DDPM reference for the 2026-12-05 blind evaluation.

Written from the linear Gaussian forward model only. No candidate package,
implementation source, earlier target outputs, or fitted coefficients are used.
Indices are zero-based: index 0 is the first noise injection. The posterior
below requires t >= 1. All reference calculations use float64.
"""

import torch


def terms(betas, x0, t, eps):
    """Return noisy input, posterior mean and broadcastable posterior variance."""
    x0 = x0.to(dtype=torch.float64)
    noise = torch.as_tensor(eps, device=x0.device, dtype=torch.float64)
    beta = torch.as_tensor(betas, device=x0.device, dtype=torch.float64)
    timestep = torch.as_tensor(t, device=x0.device, dtype=torch.long)
    if noise.shape != x0.shape or timestep.shape != (x0.shape[0],):
        raise ValueError("Expected matched image and noise tensors and one timestep per example")
    if beta.ndim != 1 or not torch.all((beta > 0) & (beta < 1)):
        raise ValueError("Expected a schedule of variances strictly between zero and one")
    if not torch.all((timestep >= 1) & (timestep < beta.numel())):
        raise ValueError("Posterior conditioning requires a timestep in [1, len(betas)-1]")

    shape = (x0.shape[0],) + (1,) * (x0.ndim - 1)
    retained = (1 - beta).cumprod(dim=0)
    previous = retained[timestep - 1].reshape(shape)
    current = retained[timestep].reshape(shape)
    innovation_var = beta[timestep].reshape(shape)
    observation_gain = (1 - innovation_var).sqrt()
    xt = current.sqrt() * x0 + (1 - current).sqrt() * noise

    # x_{t-1} conditional on x_0 is a Gaussian prior. Regard x_t as a noisy
    # linear observation of that variable and combine their precisions.
    prior_mean = previous.sqrt() * x0
    prior_var = 1 - previous
    posterior_var = (prior_var.reciprocal() + observation_gain.square() / innovation_var).reciprocal()
    posterior_mean = posterior_var * (prior_mean / prior_var + observation_gain * xt / innovation_var)
    return xt, posterior_mean, posterior_var


def loss(pred, eps):
    """Per-example unweighted mean square across all non-batch dimensions."""
    if pred.shape != eps.shape or pred.ndim < 1:
        raise ValueError("Prediction and noise must have the same batched shape")
    residual = pred.to(dtype=torch.float64) - eps.to(device=pred.device, dtype=torch.float64)
    return residual.reshape(pred.shape[0], -1).square().mean(dim=1)


if __name__ == "__main__":
    # beta0=9/25, beta1=7/16 gives sqrt(alpha_bar1)=3/5 and noise scale 4/5.
    # In covariance form the update gain is (9/25)(3/4)/(16/25)=27/64,
    # and conditional variance is (9/25)(7/16)/(16/25)=63/256.
    x = torch.tensor([[5.0], [-1.0]], dtype=torch.float64)
    e = torch.tensor([[-2.0], [0.5]], dtype=torch.float64)
    xt, posterior_mean, posterior_var = terms([9 / 25, 7 / 16], x, [1, 1], e)
    torch.testing.assert_close(xt, torch.tensor([[7 / 5], [-1 / 5]], dtype=torch.float64))
    torch.testing.assert_close(posterior_mean, torch.tensor([[133 / 40], [-101 / 160]], dtype=torch.float64))
    torch.testing.assert_close(posterior_var, torch.full_like(x, 63 / 256))
    pred = torch.tensor([[1., -3.], [5., 1.]], dtype=torch.float64, requires_grad=True)
    scores = loss(pred, torch.zeros_like(pred))
    torch.testing.assert_close(scores, torch.tensor([5., 13.], dtype=torch.float64))
    torch.testing.assert_close(torch.autograd.grad(scores.sum(), pred)[0], pred)
    print("Independent two-step Gaussian posterior and per-example MSE/gradient checks passed.")
