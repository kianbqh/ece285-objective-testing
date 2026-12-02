"""Independently grade all frozen responses against analytic derivatives on extra fixtures."""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "phase2/results/extensions"
sys.path.insert(0, str(ROOT / "phase2/extensions/repair"))
from safe_program import compile_program

# Rows are (seed, batch, channels, height, width, latent). The independent
# grader never calls the public or hidden mathematical reference functions.
GEOMETRIES = [(2112, 2, 1, 4, 7, 3), (2991, 3, 3, 2, 3, 4),
              (12, 1, 2, 3, 4, 5), (162, 4, 2, 2, 3, 1)]


def select_source(source, extract):
    if not extract:
        return source
    candidates = []
    for match in re.finditer(r"^```(?:py(?:thon)?)?\s*\n([\s\S]*?)^[ \t]*```\s*$",
                             source, flags=re.MULTILINE | re.IGNORECASE):
        try:
            module = ast.parse(match[1])
        except SyntaxError:
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == "objective"
               for node in module.body):
            candidates.append(match[1])
    return candidates[0] if len(candidates) == 1 else source


def fixture(task, geometry):
    seed, batch, channels, height, width, latent = geometry
    rng = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    shape = (batch, channels, height, width)
    pixels = channels * height * width
    a = torch.randn(shape, generator=rng, dtype=dtype).requires_grad_()
    b = torch.randn(shape, generator=rng, dtype=dtype)
    w = torch.rand((batch,), generator=rng, dtype=dtype) * 1.4 + 0.3
    if task.startswith("D"):
        c = torch.randn(shape, generator=rng, dtype=dtype)
        d = torch.rand((batch,), generator=rng, dtype=dtype) * 0.8 + 0.1
        velocity = d.sqrt().reshape(batch, 1, 1, 1)*b - (1-d).sqrt().reshape(batch, 1, 1, 1)*c
        target = {"D1": b, "D2": c, "D3": velocity}[task]
        denominator = w.sum() if task == "D2" else batch
        resid = a - target
        loss = (w*resid.square().mean((1, 2, 3))).sum() / denominator
        grads = (2*resid*w.reshape(batch, 1, 1, 1)/(denominator*pixels),)
        return (a, b, c, d, w), (a,), loss, grads
    b = b.sigmoid()
    c = torch.randn(batch, latent, generator=rng, dtype=dtype).requires_grad_()
    d = torch.randn(batch, latent, generator=rng, dtype=dtype).clamp(-1, 1).requires_grad_()
    kl = 0.5*(torch.exp(d) + c*c - 1 - d).sum(-1)
    bce = F.binary_cross_entropy_with_logits(a, b, reduction="none")
    if task == "V1":
        loss = bce.sum((1, 2, 3)).mean() + (0.37*kl).mean()
        recon_grad = (a.sigmoid()-b) / batch
        kl_weight = 0.37*torch.ones_like(w)/batch
    elif task == "V2":
        normalized = w / w.sum()
        recon = (a-b).square().sum((1, 2, 3))
        loss = ((recon + 0.7*kl)*normalized).sum()
        recon_grad = 2*(a-b)*normalized.reshape(batch, 1, 1, 1)
        kl_weight = 0.7*normalized
    else:
        assert task == "V3"
        loss = (bce.mean((1, 2, 3)) + w*kl).mean()
        recon_grad = (a.sigmoid()-b)/(batch*pixels)
        kl_weight = w/batch
    return (a, b, c, d, w), (a, c, d), loss, (recon_grad, c*kl_weight[:, None],
                                                  0.5*torch.expm1(d)*kl_weight[:, None])


def grade(record, extract):
    try:
        func = compile_program(select_source(record["response"], extract))
    except (ValueError, SyntaxError):
        return "format"
    for geometry in GEOMETRIES:
        inputs, active, expected, looking_for = fixture(record["task"], geometry)
        try:
            value = func(*inputs)
            if (not torch.is_tensor(value) or value.ndim or value.dtype != expected.dtype
                    or not torch.allclose(value, expected, rtol=1e-6, atol=1e-8)):
                return "wrong_value"
            observed = torch.autograd.grad(value, active, allow_unused=True)
            if any(v is None or not torch.allclose(v, g, rtol=1e-6, atol=1e-8)
                   for v, g in zip(observed, looking_for)):
                return "wrong_gradient"
        except (ValueError, SyntaxError, TypeError, RuntimeError, KeyError, IndexError, AttributeError,
                NameError, ZeroDivisionError, OverflowError):
            return "cannot_evaluate"
    return "passed"


def cohort(path, seeds):
    raw = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in (path/"calls").glob("*.json")}
    arms = ("initial", "A", "B", "C")
    expected = {f"{task}-{s}-{arm}" for task in ("V1", "V2", "V3", "D1", "D2", "D3")
                for s in seeds for arm in arms}
    if set(raw) != expected:
        raise ValueError(f"Unexpected or missing submissions in {path}")
    for record in raw.values():
        if hashlib.sha256(record["response"].encode()).hexdigest() != record["response_sha256"]:
            raise ValueError("Original text digest mismatch")
        if record["arm"] != "initial" and (record["messages"][-2]["content"] !=
                raw[record["program_id"]+"-initial"]["response"] or record["settings"]["max_new_tokens"] != 384):
            raise ValueError("Original program or generation cap changed across arms")
    generated = [r for r in raw.values() if "seconds" in r]
    result = dict(programs=len(seeds)*6, archived_texts=len(raw), model_calls=len(generated),
                  summed_generation_seconds=round(sum(r["seconds"] for r in generated), 1),
                  capped_generations=sum(not r["ended_with_eos"] for r in generated))
    for name, extract in (("strict", False), ("unique_function", True)):
        outcomes = {k: grade(raw[k], extract) for k in sorted(raw)}
        passed = [k for k,v in outcomes.items() if v == "passed"]
        result[name] = dict(passed=passed,
                            counts={arm: sum(k.endswith("-"+arm) for k in passed) for arm in arms},
                            outcomes=outcomes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = dict(geometry_fields=["seed","batch","channels","height","width","latent"], geometries=GEOMETRIES,
                   dtype="float64", atol=1e-8, rtol=1e-6,
                   natural=cohort(RESULTS/"repair", (701,1701)),
                   controlled=cohort(RESULTS/"repair/controlled", (2701,)))
    contents = json.dumps(results, indent=2) + "\n"
    if args.out:
        args.out.write_bytes(contents.encode("utf-8"))
    for name in ("natural", "controlled"):
        print(name, {k:results[name][k]["counts"] for k in ("strict","unique_function")})


if __name__ == "__main__":
    main()
