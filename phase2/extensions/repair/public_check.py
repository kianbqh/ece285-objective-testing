"""Produce one fixed public feedback fixture per initial program, separate from hidden grading."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from design import OUT, SEEDS, TASKS
from safe_program import compile_program


def fixture(task):
    g = torch.Generator().manual_seed(28500)
    def normal(*shape):
        return torch.randn(shape, generator=g, dtype=torch.float64)
    a = normal(3, 2, 4, 5).requires_grad_()
    b = normal(*a.shape)
    w = torch.tensor([0.4, 1.1, 1.7], dtype=torch.float64)
    if task.startswith("V"):
        return a, b.sigmoid(), normal(3, 4).requires_grad_(), normal(3, 4).requires_grad_(), w
    return a, b, normal(*a.shape), torch.tensor([0.17, 0.53, 0.89], dtype=a.dtype), w


def reference(task, a, b, c, d, w):
    if task.startswith("D"):
        targets = dict(D1=b, D2=c, D3=d.sqrt()[:, None, None, None]*b - (1-d).sqrt()[:, None, None, None]*c)
        mse = (a - targets[task]).square().flatten(1).mean(1)
        return (w * mse).sum() / (w.sum() if task == "D2" else len(w))
    kl = (c.square() + d.exp() - 1 - d).sum(1) / 2
    bce = F.binary_cross_entropy_with_logits(a, b, reduction="none").flatten(1)
    if task == "V1":
        return (bce.sum(1) + 0.37 * kl).mean()
    if task == "V2":
        return (w * ((a-b).square().flatten(1).sum(1) + 0.7 * kl)).sum() / w.sum()
    return (bce.mean(1) + w * kl).mean()


def failed(ordinary):
    return dict(ordinary=ordinary, reference="Unavailable because the function could not be evaluated.",
                diagnostic="Unavailable because the function could not be evaluated.", public_pass=False)


def grade(task, candidate):
    args = fixture(task)
    try:
        fn = compile_program(candidate)
        observed = fn(*args)
        if not torch.is_tensor(observed) or observed.ndim != 0 or not torch.isfinite(observed).item():
            return failed("Expected a finite scalar tensor.")
        active = [args[0], args[2], args[3]] if task.startswith("V") else [args[0]]
        grads = torch.autograd.grad(observed, active, allow_unused=True) if observed.requires_grad else (None,) * len(active)
        if any(g is not None and not torch.isfinite(g).all() for g in grads):
            return failed("The loss is finite; the backward pass produced non-finite values.")
        ordinary = (f"Ran successfully on batch=3, image shape=[3,2,4,5]. Finite scalar={observed.item():.6g}. "
                    f"Connected gradient groups={sum(g is not None for g in grads)}/{len(active)}.")
    except (ValueError, TypeError, RuntimeError, KeyError, IndexError, OverflowError, ZeroDivisionError, SyntaxError) as exc:
        return failed(f"Execution failed: {type(exc).__name__}: {str(exc)[:220]}")
    expected = reference(task, *args)
    target = torch.autograd.grad(expected, active)
    actual = [g if g is not None else torch.zeros_like(p) for g,p in zip(grads, active)]
    y = torch.cat([g.flatten() for g in actual])
    x = torch.cat([g.flatten() for g in target])
    absolute = abs(observed.item() - expected.item())
    rel = float(torch.linalg.vector_norm(y-x) / torch.linalg.vector_norm(x).clamp_min(1e-12))
    passed = (bool(torch.isclose(observed, expected, rtol=1e-6, atol=1e-8))
              and all(torch.allclose(ob, ex, rtol=1e-6, atol=1e-8) for ob, ex in zip(actual, target)))
    ref = (f"{'PASS' if passed else 'FAIL'}. Absolute loss discrepancy={absolute:.3g}; "
           f"relative norm of combined gradient discrepancy={rel:.3g}.")
    names = ("decoder output", "posterior mean", "posterior log variance") if task.startswith("V") else ("network output",)
    lines = []
    with torch.no_grad():
        for name, got, want in zip(names, actual, target):
            got = got.flatten(1)
            want = want.flatten(1)
            scales = (got*want).sum(1) / want.square().sum(1).clamp_min(1e-16)
            orth = torch.linalg.vector_norm(got - scales[:, None]*want) / torch.linalg.vector_norm(want).clamp_min(1e-12)
            numbers = ", ".join(f"{value:.3g}" for value in scales)
            lines.append(f"{name}: observed gradient as a multiple of expected per example=[{numbers}]; "
                         f"relative residual after projection={float(orth):.3g}.")
    diag = "A correct gradient has scale 1 and zero residual. " + " ".join(lines)
    return dict(ordinary=ordinary, reference=ref, diagnostic=diag, public_pass=passed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    out = p.parse_args().out
    torch.set_num_threads(1)
    records = {}
    for task in TASKS:
        for seed in SEEDS:
            uid = f"{task}-{seed}"
            row = json.loads((out / "calls" / f"{uid}-initial.json").read_text(encoding="utf-8"))
            records[uid] = grade(task, row["response"])
    path = out / "public_feedback.json"
    formatted = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != formatted:
        raise ValueError("Existing public feedback differs; use a fresh output directory")
    path.write_text(formatted, encoding="utf-8")
    print("Initial feedback complete", len(records))


if __name__ == "__main__":
    main()
