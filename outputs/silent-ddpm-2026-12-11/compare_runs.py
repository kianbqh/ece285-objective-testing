"""Audit pairing and summarize the discovery or complete dataset without seeing history."""
import argparse
import csv
import json
from pathlib import Path
from paired_metrics import compare_pair

HERE = Path(__file__).resolve().parent


def collect(seed):
    versions = {}
    traces = {}
    for label in ("A","B"):
        folder = HERE / "measurements" / f"{label}-{seed}"
        versions[label] = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        with (folder/"loss.csv").open(newline="",encoding="utf-8") as f:
            traces[label] = [float(row["own_training_loss"]) for row in csv.DictReader(f)]
    a,b=versions["A"],versions["B"]
    for k in ("seed","initial_sha256","paired_stream_sha256","sampler","sampling_seed","sampling_rng_start_sha256",
              "sampling_rng_end_sha256","samples","objective","min_snr","batch","steps"):
        if a[k]!=b[k]:raise ValueError(f"Pair mismatch for seed {seed} in {k}")
    for k in ("classifier_sha256","reference_float32_sha256","n_generated","n_real"):
        if a["score"][k]!=b["score"][k]:raise ValueError(f"Scorer mismatch in {k}")
    if len(traces["A"])!=a["steps"] or len(traces["B"])!=b["steps"]:
        raise ValueError("Incomplete loss trace")
    result=compare_pair(traces["A"],traces["B"],a["score"]["feature_fd"],b["score"]["feature_fd"])
    for label in ("A","B"):
        result[f"validation_mse_{label}"]=versions[label]["validation"][-1]["unweighted_validation_mse"]
    return dict(seed=seed,paired=True,**result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=("discovery","all"),required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    seeds=(109,227) if args.stage=="discovery" else (109,227,463)
    report=[collect(seed) for seed in seeds]
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for row in report:
        print(row["seed"],"FD",round(row["distance_A"],3),round(row["distance_B"],3),"tail loss",
              round(row["loss_A"]["last"],5),round(row["loss_B"]["last"],5),"worse",row["worse"])
