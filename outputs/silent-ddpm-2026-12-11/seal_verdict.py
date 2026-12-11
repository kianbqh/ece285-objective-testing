"""Freeze the numerical blind verdict before requesting the custodian's answer."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def main():
    data=read("05-all-metrics.json")
    if [x["seed"] for x in data] != [109,227,463]:
        raise ValueError("Missing planned paired seed")
    inputs=[HERE/name for name in ("01-lock.json","target-commitment.json","02-config-lock.json",
            "04-discovery-lock.json","05-all-metrics.json","objective_blind_verdict.md",
            "objective_sampler_comparison.json","compare_runs.py","train_pair.py","seal_verdict.py")]
    inputs.extend(sorted((HERE/"measurements").glob("*/*.json")))
    inputs.extend(sorted((HERE/"measurements").glob("*/*.csv")))
    inputs.extend(sorted((HERE/"measurements").glob("*/*.png")))
    verdict={
        "utc":datetime.now(timezone.utc).isoformat(),
        "label_diagnosis":"A faulty; B passes tested objective and gradient checks.",
        "predicted_fix":"Enable Min-SNR by upper-clipping SNR at gamma, replacing a lower clip. Correct epsilon-prediction weight is min(SNR,gamma)/SNR. The noised inputs and zero-error targets agree. Fixed-denoiser tested DDIM trajectories are identical.",
        "case_selection":"One of four common configurations selected by black-box objective difference before any formal quality outcome.",
        "per_seed_FD_ratio_A_over_B":[r["distance_A"]/r["distance_B"] for r in data],
        "all_runs_own_loss_finite_and_stable":all(r["loss_"+k]["stable"] for r in data for k in ("A","B")),
        "all_pairs_raw_tails_close":all(r["tail_losses_close"] for r in data),
        "all_pairs_A_worse_by_20_percent":all(r["worse"]=="A" and r["quality_gap_at_least_20pct"] for r in data),
        "heldout_seed":data[-1],
        "evidence_sha256":{p.relative_to(HERE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    path=HERE/"05-pre-reveal-verdict.json"
    with path.open("x",encoding="utf-8") as f:
        json.dump(verdict,f,indent=2,allow_nan=False)
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
