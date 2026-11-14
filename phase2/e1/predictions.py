"""Predicted outcomes from the midterm report, Table 1, frozen before E1 runs.

Predictions are statuses for every probe of a (family, case). Columns:
S-finite, S-grad, M, C0, Enc (encoder rule alone), C1.
"""

from __future__ import annotations

P, F, NA, GAP = "pass", "fail", "not_applicable", "pass_with_gaps"

METHODS = ("s_finite", "s_gradcheck", "m_reference", "c0", "encoder_rule", "c1")
METHOD_LABELS = {
    "s_finite": "S-finite", "s_gradcheck": "S-grad", "m_reference": "M",
    "c0": "C0", "encoder_rule": "Enc.", "c1": "C1",
}

CATALOG = {
    "vae": {
        "correct": ["canonical", "equivalent_reduction", "distribution_kl", "frozen_encoder"],
        "incorrect": ["beta_all", "kl_omitted", "kl_sign", "detach_recon"],
    },
    "ddpm": {
        "correct": ["canonical", "equivalent_reduction", "weighted_mse", "microbatch_equivalent"],
        "incorrect": ["target_x0", "reduction_sum", "target_bias", "detach_pred"],
    },
}


def _row(s_finite, s_grad, m, c0, enc, c1):
    return dict(zip(METHODS, (s_finite, s_grad, m, c0, enc, c1)))


PREDICTED = {
    # incorrect VAE variants
    ("vae", "beta_all"): _row(P, P, F, F, F, F),
    ("vae", "kl_omitted"): _row(P, P, F, P, F, F),
    ("vae", "kl_sign"): _row(P, P, F, P, F, F),
    ("vae", "detach_recon"): _row(P, F, F, P, P, GAP),
    # incorrect DDPM variants
    ("ddpm", "target_x0"): _row(P, P, F, F, NA, F),
    ("ddpm", "reduction_sum"): _row(P, P, F, F, NA, F),
    ("ddpm", "target_bias"): _row(P, P, F, P, NA, P),
    ("ddpm", "detach_pred"): _row(F, F, F, F, NA, F),
    # correct variants: pass every applicable check
    ("vae", "canonical"): _row(P, P, P, P, P, P),
    ("vae", "equivalent_reduction"): _row(P, P, P, P, P, P),
    ("vae", "distribution_kl"): _row(P, P, P, P, P, P),
    ("vae", "frozen_encoder"): _row(P, P, P, P, NA, P),
    ("ddpm", "canonical"): _row(P, P, P, P, NA, P),
    ("ddpm", "equivalent_reduction"): _row(P, P, P, P, NA, P),
    ("ddpm", "weighted_mse"): _row(P, P, P, P, NA, P),
    ("ddpm", "microbatch_equivalent"): _row(P, P, P, P, NA, P),
}
