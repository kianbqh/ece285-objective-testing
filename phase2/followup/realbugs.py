"""R1: real VAE loss bugs from public examples, replayed in the local harness (no adapter needed).

    python phase2/followup/realbugs.py --out phase2/results/followup/<run-id>

Each version re-implements, on our MLP VAE A, the loss *formula* of a real piece of public code. The declared
objective is the one those examples intend: the per-image negative ELBO, R + K (beta = 1), averaged over the
batch. To run the beta-rules, the beta knob multiplies the KL term exactly as each version writes it, which is
how a user would turn that code into a beta-VAE.

| Version | Source | Formula (per batch of B images, D = 784 pixels, d = latent size) |
|---|---|---|
| examples_pre296 | pytorch/examples vae/main.py before PR 296 (2018-02) | mean-BCE over B*D + KLsum / (B*D) |
| examples_issue290 | the fix proposed in pytorch/examples issue 290 | mean-BCE over B*D + KLsum / (B*d) |
| examples_current | pytorch/examples vae/main.py after PR 296 | BCE summed over the batch + KL summed over the batch |
| keras_issue270 | keras-io VAE example (issue 270) | per-image summed BCE + KL averaged over latent dims, batch mean |
| examples_issue298 | the KL expression reported as sign-flipped in issues 298 / 824 (it is correct) | -0.5 sum(1 + logvar - mu^2 - exp(logvar)) |

The first three change the loss by a constant factor or change the effective beta; the last is a negative
control and must pass. Every check, and the diagnosis of A4, is run on each version.
"""
from __future__ import annotations

import argparse
import pathlib
import time

import torch
from torch.nn import functional as F

import diagnose
from common import IMPLEMENTATIONS, load_dataset, probe, ref, rules, run_e1, table, vae, write

SEED_BASE = 95000
DECLARED_BETA = 1.0
D = 784
SOURCES = {
    "examples_pre296": "https://github.com/pytorch/examples/pull/296",
    "examples_issue290": "https://github.com/pytorch/examples/issues/290",
    "examples_current": "https://github.com/pytorch/examples/blob/main/vae/main.py",
    "keras_issue270": "https://github.com/keras-team/keras-io/issues/270",
    "examples_issue298": "https://github.com/pytorch/examples/issues/298",
}
EXPECTED = {  # predicted from the formulas before running: (verdict, diagnosis in terms of a R + b K)
    "examples_pre296": ("flagged", "constant scale 1/(D) on both terms (a = b = 1/784)"),
    "examples_issue290": ("flagged", "a = 1/784, b = 1/d: effective beta = 784/d relative to R"),
    "examples_current": ("flagged", "constant scale B on both terms"),
    "keras_issue270": ("flagged", "b = 1/d: KL weight 1/d"),
    "examples_issue298": ("pass", "a = b = 1"),
}


def bce_sum(logits, x):
    return F.binary_cross_entropy_with_logits(logits, x, reduction="sum")


def kl_terms(mu, logvar):
    return -0.5 * (1 + logvar - mu.square() - logvar.exp())  # [B, d], the examples' expression


def version_loss(version, out, x, beta):
    logits, mu, logvar = out["logits"], out["mu"], out["logvar"]
    b, d = x.shape[0], mu.shape[1]
    kl = kl_terms(mu, logvar)
    if version == "examples_pre296":
        return bce_sum(logits, x) / (b * D) + beta * kl.sum() / (b * D)
    if version == "examples_issue290":
        return bce_sum(logits, x) / (b * D) + beta * kl.sum() / (b * d)
    if version == "examples_current":
        return bce_sum(logits, x) + beta * kl.sum()
    if version == "keras_issue270":
        return bce_sum(logits, x) / b + beta * kl.mean(1).mean()
    if version == "examples_issue298":
        return bce_sum(logits, x) / b + beta * kl.sum(1).mean()
    raise ValueError(version)


def checks(p, version) -> dict:
    model, x, noise = p["model"], p["x"], p["noise"]
    params = [q for q in model.parameters() if q.requires_grad]
    tol = {"atol": rules.ATOL, "rtol": rules.RTOL}

    def at(beta):
        out = model(x, noise)
        return {"loss": version_loss(version, out, x, beta), "outputs": out}

    res = {"s_finite": run_e1.s_finite(at(DECLARED_BETA)["loss"], params)["status"]}
    cur = at(DECLARED_BETA)
    res["m_reference"] = ref.compare_loss_and_gradients(cur["loss"], ref.vae_reference_loss(cur["outputs"], x, DECLARED_BETA),
                                                        params, **tol)["status"]
    dec = rules.vae_decoder_rule(lambda b: at(b)["loss"], vae.decoder_parameters(model), **tol)
    enc = rules.vae_encoder_rule(at, vae.encoder_parameters(model), **tol)
    res.update({"c0": dec.get("raw_status", dec["status"]), "encoder_rule": enc["status"],
                "c1": rules.aggregate([dec["status"], enc["status"]])})
    # Diagnosis: g = a grad R_ref + b grad K_ref at the declared beta.
    out = model(x, noise)
    loss = version_loss(version, out, x, DECLARED_BETA)
    g = diagnose.flat_grad(loss, params)
    g_r = diagnose.flat_grad(ref.vae_reference_loss(out, x, 0.0), params)
    g_k = diagnose.flat_grad(rules.reference_kl(out["mu"], out["logvar"]), params)
    coefs, resid, _, _ = diagnose.lstsq([g_r, g_k], g)
    res.update({"a_R": coefs[0], "b_K": coefs[1], "fit_residual": resid})
    return res


def describe(a, b) -> str:
    if abs(a - 1) < 1e-6 and abs(b - DECLARED_BETA) < 1e-6:
        return "matches the declared objective"
    if abs(a - b) < 1e-6 * max(abs(a), 1e-12):
        return f"whole loss scaled by {a:.4g}"
    return f"R weight {a:.4g}, KL weight {b:.4g}: effective beta {b / a:.4g} (declared {DECLARED_BETA:g})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--data-root", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    start = time.perf_counter()
    ds = load_dataset("vae", args.data_root)
    rows = []
    for version in SOURCES:
        for impl in ("a",):  # implementation B's latent size is the same; one implementation is enough here
            for k in range(args.seeds):
                p = probe("vae", impl, "canonical", SEED_BASE + k, ds)
                rows.append({"version": version, "impl": impl, "seed": SEED_BASE + k, **checks(p, version)})
    md_rows = []
    for version in SOURCES:
        rr = [r for r in rows if r["version"] == version]
        flagged = {c: sum(r[c] == "fail" for r in rr) for c in ("s_finite", "m_reference", "c0", "encoder_rule", "c1")}
        a = sum(r["a_R"] for r in rr) / len(rr)
        b = sum(r["b_K"] for r in rr) / len(rr)
        md_rows.append([f"[`{version}`]({SOURCES[version]})", EXPECTED[version][0]]
                       + [f"{flagged[c]}/{len(rr)}" for c in ("s_finite", "m_reference", "c0", "encoder_rule", "c1")]
                       + [f"{a:.4g}", f"{b:.4g}", describe(a, b), f"{max(r['fit_residual'] for r in rr):.0e}"])
    md = ["# R1: real VAE loss bugs from public examples", "",
          f"MLP VAE A, latent size d = {vae.LATENT_DIM}, {args.seeds} probes per version, float64, E1 tolerances. "
          f"Declared objective: per-image R + K (beta = 1), batch mean. Cells count probes on which each check "
          f"fails (flags the version). The diagnosis fits the gradient as a grad R + b grad K.", "",
          table(["Version (source)", "Predicted", "S-finite", "M", "C0", "Enc.", "C1", "a", "b", "Diagnosis",
                 "Fit residual"], md_rows), "",
          "With d = 8 here (20 in the original example), the issue-290 formula gives an effective beta of 784/d = 98 "
          "(39.2 in the original), and the keras formula 1/d = 0.125 (1/2 in the keras example's 2-d latent space)."]
    write(args.out, "r1_real_bugs", {"sources": SOURCES, "expected": EXPECTED, "rows": rows,
                                     "seconds": time.perf_counter() - start}, "\n".join(md))


if __name__ == "__main__":
    main()
