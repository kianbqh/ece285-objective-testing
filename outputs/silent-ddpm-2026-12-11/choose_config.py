"""Choose the training configuration from blinded, equal-residual probes only."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select():
    inputs = {k: HERE / f"objective_{k}_l2.json" for k in ("A", "B")}
    rows = {k: json.loads(p.read_text(encoding="utf-8"))["rows"] for k, p in inputs.items()}
    profiles = []
    for obj in ("pred_noise", "pred_v"):
        for snr in (True, False):
            record = {"objective": obj, "min_snr": snr}
            for label in ("A", "B"):
                subset = [r for r in rows[label] if r["objective"] == obj and r["min_snr"] == snr]
                times = sorted(set(r["t"] for r in subset))
                if len(times) != 6 or len(subset) != 12:
                    raise ValueError("Incomplete probe")
                weights = [fmean(r["observed_weight"] for r in subset if r["t"] == t) for t in times]
                record[label] = weights
                record["reference_matches_"+label] = sum(r["weight_pass"] for r in subset)
            a, b = record["A"], record["B"]
            record["normalized_total_variation"] = sum(abs(x/sum(a)-y/sum(b)) for x,y in zip(a,b))/2
            record["relative_scale_difference"] = abs(sum(a)-sum(b))/max(sum(a),sum(b))
            profiles.append(record)
    def rank(r):
        return (round(r["normalized_total_variation"],6),round(r["relative_scale_difference"],6),
                r["objective"] == "pred_noise",r["min_snr"])
    selection = max(profiles,key=rank)
    sources = list(inputs.values()) + [HERE/s for s in ("01-protocol.md","02-training-plan.md","objective_probe.py",
                                     "train_pair.py","mnist_scoring.py","paired_metrics.py","target_api.py","choose_config.py")]
    result = {"utc": datetime.now(timezone.utc).isoformat(), "selected": selection, "profiles": profiles,
              "input_sha256": {p.name:sha(p) for p in sources}}
    path = HERE/"02-config-lock.json"
    with path.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(selection))


if __name__ == "__main__":
    select()
