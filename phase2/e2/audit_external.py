"""Audit the frozen 100-probe experiment and the ten clean BCE controls from saved records."""
import argparse
from collections import Counter
import json
from pathlib import Path


TARGETS = {
    "pythae": ("clean", "beta_all", "kl_omitted", "kl_sign", "detach_recon"),
    "lucidrains": ("clean", "target_x0", "reduction_sum", "target_bias", "detach_pred"),
}


def counts(rows, fn):
    return dict(sorted(Counter(fn(r) for r in rows).items()))


def audit(run):
    output = {}
    table = ["# External implementation results", "",
             "Each row covers ten seeds. A flag is the check outcome `fail`. "
             "The DDPM fixed-input rule supplies the only component of DDPM C1. "
             "Its primary input tolerance is 1e-8. The secondary analysis changes it to 1e-5 "
             "and retains the same gradient thresholds and stored observations.", "",
             "| Target / version | Probes | S-finite | M | C1 primary | DDPM rule primary | DDPM rule secondary | Differentiable loss |",
             "|---|---:|---|---|---|---|---|---:|"]
    for target, versions in TARGETS.items():
        rows = [json.loads(line) for line in (run / f"{target}.jsonl").read_text(encoding="utf-8").splitlines()]
        plan = json.loads((run / f"{target}_plan.json").read_text(encoding="utf-8"))
        if (not plan.get("finished_utc") or set(plan["workers"]) != set(versions)
                or any(v["exit_code"] for v in plan["workers"].values())):
            raise ValueError(f"{target}: worker did not finish")
        def setting(r):
            if target == "pythae" and r["settings"] in [
                {"latent_dim": 8, "reconstruction_loss": "mse"}, {"latent_dim": 8, "reconstruction_loss": "bce"}
            ]:
                return r["settings"]["reconstruction_loss"]
            if target == "lucidrains" and r["settings"] == {}:
                return "eps"
            raise ValueError(f"Unknown frozen setting {r['settings']}")
        groups = [(v, "mse" if target == "pythae" else "eps") for v in versions]
        if target == "pythae":
            groups.append(("clean", "bce"))
        expected = Counter((v, s, k) for v, s in groups for k in range(90000, 90010))
        for dataset in (rows, plan["expected"]):
            if Counter((r["version"], setting(r), r["seed"]) for r in dataset) != expected:
                raise ValueError(f"{target}: missing, duplicate or unexpected task")
        for r in rows:
            if r["status"] != "complete" or r["target"] != target:
                raise ValueError(f"Incomplete row: {target}/{r['version']}/{r['seed']}")
        if len({r["source_sha256"] for r in rows}) != len(versions):
            raise ValueError(f"{target}: expected one distinct source hash per version")
        for v, s in groups:
            subset = [r for r in rows if r["version"] == v and setting(r) == s]
            if len({(r["target_commit"], r["source_sha256"]) for r in subset}) != 1:
                raise ValueError("Mixed target revisions")
            stats = {k: counts(subset, lambda r: r[k]["status"]) for k in ("s_finite","m_reference","c1")}
            if target == "lucidrains":
                stats["ddpm_primary"] = counts(subset, lambda r: r["ddpm_rule"]["status"])
                stats["ddpm_secondary"] = counts(subset, lambda r: r["secondary_ddpm"]["rule_status"])
                residuals = []
                for r in subset:
                    d = r["ddpm_rule"]
                    residuals.append(d["input_max_residual"])
                    # Recompute from raw norms. The DDPM rule keeps a failing residual
                    # even when the expected signal is too small to establish a pass.
                    for tol, recorded in [(1e-8, d["status"]), (1e-5, r["secondary_ddpm"]["rule_status"])]:
                        result = ("inconclusive" if d["input_max_residual"] > tol else
                                  "fail" if d["residual_l2"] > 1e-7 + 1e-5*max(d["delta_obs_l2"],d["delta_exp_l2"]) else
                                  "insufficient_evidence" if d["delta_exp_l2"] <= 1e-7 + 1e-5*max(d["g1_l2"],d["g2_l2"]) else "pass")
                        if result != recorded:
                            raise ValueError(f"Rescore mismatch {target}/{v}/{r['seed']}")
                stats["input_residual_range"] = [min(residuals), max(residuals)]
            stats["loss_requires_grad"] = sum(r["loss_requires_grad"] for r in subset)
            label = f"{target}/{v}/{s}"
            output[label] = stats
            def cell(key):
                return ", ".join(f"{k} {n}" for k,n in stats.get(key,{}).items()) or "n/a"
            table.append("| " + " | ".join([label, str(len(subset)), cell("s_finite"), cell("m_reference"),
                                         cell("c1"), cell("ddpm_primary"), cell("ddpm_secondary"),
                                         str(stats["loss_requires_grad"])]) + " |")
    return output, "\n".join(table) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--write", action="store_true", help="also write the audited table and JSON to the run")
    args = parser.parse_args()
    stats, markdown = audit(args.run)
    print(markdown)
    if args.write:
        (args.run / "audited_table.md").write_text(markdown, encoding="utf-8")
        (args.run / "audited_results.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
