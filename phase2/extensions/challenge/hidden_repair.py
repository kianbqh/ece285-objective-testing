"""Independent held-out tests for the six tensor-objective writing tasks.

The generator gets the public mathematical specifications. It never receives
this module, seeds, reference implementation or test feedback.
"""
import torch


GEOMETRIES = (
    (37273, 3, 2, 4, 5, 7),
    (81979, 1, 3, 2, 4, 3),
    (57991, 4, 1, 3, 4, 2),
    (23761, 2, 2, 2, 3, 5),
)
TASKS = ("V1", "V2", "V3", "D1", "D2", "D3")


def inputs(task, geometry):
    seed, batch, channels, height, width, latent = geometry
    rng = torch.Generator().manual_seed(seed)
    def normal(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float64)
    def pixels():
        return normal(batch, channels, width, height).transpose(-1, -2)
    a = (2.2*pixels()).requires_grad_()
    w = torch.linspace(0.25, 2.7, batch, dtype=torch.float64)[torch.randperm(batch, generator=rng)] * 1.31
    if task.startswith("V"):
        b = torch.sigmoid(pixels())
        c = normal(batch, latent).requires_grad_()
        d = (0.6*normal(batch, latent)).requires_grad_()
    else:
        b, c = pixels(), pixels()
        d = torch.linspace(0.04, 0.91, batch, dtype=torch.float64)[torch.randperm(batch, generator=rng)]
    return a, b, c, d, w


def reference(task, a, b, c, d, w):
    if task.startswith("V"):
        terms = []
        for i in range(len(a)):
            kl = (torch.expm1(d[i]) - d[i] + c[i].square()).sum() / 2
            if task == "V2":
                terms.append(w[i]*((a[i]-b[i]).square().sum() + 0.7*kl))
            else:
                bce = torch.logaddexp(torch.zeros_like(a[i]), a[i]) - a[i]*b[i]
                if task == "V1":
                    terms.append(bce.sum() + 0.37*kl)
                else:
                    terms.append(bce.mean() + w[i]*kl)
        return torch.stack(terms).sum() / (w.sum() if task == "V2" else len(a))
    terms = []
    for i in range(len(a)):
        if task == "D1":
            target = b[i]
        elif task == "D2":
            target = c[i]
        else:
            target = d[i].sqrt()*b[i] - (1-d[i]).sqrt()*c[i]
        terms.append(w[i]*(a[i]-target).square().mean())
    return torch.stack(terms).sum() / (w.sum() if task == "D2" else len(a))


def compare(candidate, task, geometry):
    expected_inputs = inputs(task, geometry)
    actual_inputs = inputs(task, geometry)
    expected = reference(task, *expected_inputs)
    result = candidate(*actual_inputs)
    if not isinstance(result, torch.Tensor) or result.ndim != 0:
        return {"verdict": "shape"}
    if not bool(torch.isfinite(result)):
        return {"verdict": "nonfinite"}
    if result.dtype != expected.dtype:
        return {"verdict": "dtype"}
    error = abs(float(result.detach()-expected.detach()))
    if not torch.allclose(result.detach(), expected.detach(), atol=1e-8, rtol=1e-6):
        return {"verdict": "value", "absolute_error": error}
    ids = (0, 2, 3) if task.startswith("V") else (0,)
    if not result.requires_grad:
        return {"verdict": "disconnected"}
    expected_grads = torch.autograd.grad(expected, [expected_inputs[j] for j in ids])
    actual_grads = torch.autograd.grad(result, [actual_inputs[j] for j in ids], allow_unused=True)
    for idx, ag, eg in zip(ids, actual_grads, expected_grads):
        if ag is None or not torch.allclose(ag, eg, atol=1e-8, rtol=1e-6):
            return {"verdict": "gradient", "argument": "abcdw"[idx]}
    return {"verdict": "pass", "absolute_error": error}


def check(candidate, task):
    if task not in TASKS:
        raise ValueError(task)
    rows = []
    for geometry in GEOMETRIES:
        try:
            entry = compare(candidate, task, geometry)
        except (ValueError, TypeError, RuntimeError, NameError, AttributeError, IndexError,
                KeyError, UnboundLocalError, ZeroDivisionError, OverflowError) as exc:
            entry = {"verdict": "exception", "type": type(exc).__name__, "message": str(exc)[:240]}
        rows.append({"seed": geometry[0], **entry})
    return {"pass": all(r["verdict"] == "pass" for r in rows), "fixtures": rows}
