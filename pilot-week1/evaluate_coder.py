"""Evaluate all four unchanged coder outputs after source inspection.

This is a local function-generation pipeline pilot, not a blinded agent study.
Primary fixture B=4; B=1 is a separately reported shape probe. Evaluation
fixtures were selected after generation, and are not preregistered test data.
"""
import ast, hashlib, json, pathlib, re, math
import runner as run
import torch
import torch.nn.functional as F
import vae_models as vae, ddpm_models as ddpm
import contracts, math_baselines as ref

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results/coder_pilot"
ATTRS = {"sum", "log_softmax", "log", "softmax", "pow", "exp", "mean", "view", "float", "shape"}

def reviewed_function(path):
    raw = path.read_text(encoding="utf-8")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.S)
    if len(blocks) != 1:
        raise ValueError("Expected the single reviewed source block")
    code = blocks[0]
    tree = ast.parse(code)
    funcs = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(n.name != "torch" or n.asname not in (None, "torch") for n in node.names):
                raise ValueError("Unreviewed import")
        elif isinstance(node, ast.ImportFrom):
            if node.module != "torch.nn.functional" or node.level or any(n.name != "binary_cross_entropy_with_logits" or n.asname for n in node.names):
                raise ValueError("Unreviewed import-from")
        elif isinstance(node, ast.FunctionDef) and node.name == "loss_fn":
            if node.decorator_list or node.args.defaults or node.args.kw_defaults or node.returns or any(a.annotation for a in node.args.args):
                raise ValueError("Unreviewed function metadata")
            funcs.append(node)
        else:
            raise ValueError("Top-level executable statement not allowed")
    if len(funcs) != 1:
        raise ValueError("Exactly one function required")
    for node in ast.walk(funcs[0]):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.While, ast.For, ast.Lambda, ast.ClassDef)):
            raise ValueError("Unreviewed syntax inside function")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Dunder names not allowed")
        if isinstance(node, ast.Attribute) and node.attr not in ATTRS:
            raise ValueError("Unreviewed attribute: " + node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in {"ValueError", "binary_cross_entropy_with_logits"}:
            raise ValueError("Unreviewed direct call")
    # Imports are removed after validation. Only the inspected tensor function
    # is compiled; this restriction is not a general-purpose security sandbox.
    namespace = {"__builtins__": {"ValueError": ValueError}, "torch": torch,
                 "binary_cross_entropy_with_logits": F.binary_cross_entropy_with_logits}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["loss_fn"], hashlib.sha256(raw.encode()).hexdigest()

def checked(fn):
    try:
        result, seconds = run.timed(fn)
        return {"result": result, "seconds": seconds}
    except Exception as exc:
        return {"result": {"status": "error", "error": str(exc), "type": type(exc).__name__}}

def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_safe(val) for val in value]
    return value

def main():
    result_path = OUT / "evaluation.json"
    if result_path.exists():
        raise FileExistsError("Keep previous evidence; use another output path for reruns")
    tasks = json.loads((OUT / "locked_tasks.json").read_text())["tasks"]
    fixtures = {"primary_batch_size": 4, "secondary_batch_size": 1, "seed": 285,
                "dtype": "float64", "device": "cuda", "vae_beta": .7,
                "timestep_values": [25, 75, 125, 175], "image_indices": "0..B-1",
                "atol": 1e-7, "rtol": 1e-5,
                "selected_after_generation": True, "repair_rounds": 0}
    (OUT / "evaluation_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
    rows = []
    for task in tasks:
        fn, source_hash = reviewed_function(OUT / (task["id"] + "_response.txt"))
        family = task["family"]
        mod = vae if family == "vae" else ddpm
        ds = run.dataset(family)
        for batch in (4, 1):
            torch.manual_seed(285); torch.cuda.manual_seed_all(285)
            model = mod.build_model("a").cuda().double().eval()
            x = run.images(ds, list(range(batch)), family).cuda().double()
            noise = torch.randn(batch, 8, device="cuda", dtype=torch.float64) if family == "vae" else torch.randn_like(x)
            t = torch.tensor([25, 75, 125, 175][:batch], device="cuda", dtype=torch.long)
            params = list(model.parameters())
            if family == "vae":
                def candidate(m, xx=x, ee=noise, beta=.7):
                    d = vae.candidate_loss(m, xx, ee, "canonical", beta)
                    o = d["outputs"]
                    d["loss"] = fn(o["logits"], xx, o["mu"], o["logvar"], beta)
                    return d
                cf = lambda: contracts.vae_beta_invariance(lambda b: candidate(model, beta=b)["loss"], vae.decoder_parameters(model))
            else:
                def candidate(m, xx=x, ee=noise, tt=t):
                    d = ddpm.candidate_loss(m, xx, ee, tt, "canonical")
                    d["loss"] = fn(d["prediction"], ee, tt)
                    return d
                weights = .5 + t.double() / 999 if task["weighted"] else torch.ones_like(t, dtype=torch.float64)
                cf = lambda: contracts.ddpm_noise_response(lambda xx, ee, tt: candidate(model, xx, ee, tt), x, noise, t, params, weights, seed=2285)
            def math_check():
                d = candidate(model)
                target = ref.vae_reference_loss(d["outputs"], x, .7) if family == "vae" else ref.ddpm_reference_loss(d["prediction"], noise, t, weights)
                return ref.compare_loss_and_gradients(d["loss"], target, params, atol=1e-7, rtol=1e-5)
            row = {"task_id": task["id"], "family": family, "batch_size": batch,
                   "primary": batch == 4, "response_sha256": source_hash}
            row["ordinary"] = checked(lambda: run.ordinary(candidate(model)["loss"], params))
            row["gradcheck"] = checked(lambda: run.parameter_gradcheck(model, candidate, 285))
            row["math_baseline"] = checked(math_check)
            row["contract"] = checked(cf)
            ordinary = row["ordinary"]["result"]
            if ordinary["status"] == "error":
                row["execution"] = "runtime_error"
            elif not torch.isfinite(torch.tensor(ordinary["loss"])):
                row["execution"] = "nonfinite_loss"
            else:
                row["execution"] = "finite_scalar"
            rows.append(row)
            print(task["id"], batch, row["execution"], {m: row[m]["result"]["status"] for m in ("ordinary", "gradcheck", "math_baseline", "contract")}, flush=True)
            result_path.write_text(json.dumps(json_safe({"fixtures": fixtures, "rows": rows}), indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "EVALUATION_COMPLETED.json").write_text(json.dumps({"requests": 4, "fixtures_per_request": 2, "rows": len(rows), "no_repair": True}), encoding="utf-8")

if __name__ == "__main__":
    main()
