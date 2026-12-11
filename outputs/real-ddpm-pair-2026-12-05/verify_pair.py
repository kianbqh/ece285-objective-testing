"""Recheck the sealed bytes and reported case counts without importing either DDPM."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(filename):
    return json.loads((ROOT / filename).read_text(encoding="utf-8-sig"))

def digest(filename):
    return hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()

def main():
    answer = read("05-answer.json")
    assert digest("05-answer.json") == read("commitment.json")["commitment"]
    assert digest("04-pre-reveal-verdict.json") == "1e74f359fa2a6a68a0f034ae3105db705195101ce7851df31331a8443883d01a"
    for lock in ("03-discovery-lock.json", "04-pre-reveal-verdict.json"):
        for path, expected in read(lock)["files"].items():
            assert digest(path) == expected, path
    for label in ("A","B"):
        assert digest(f"reveal/{label}-files.json") == answer["snapshot_manifests"][label]
        fixed_counts = Counter()
        mse_counts = 0
        for split in ("discovery","holdout"):
            for row in read(f"{split}-kl-{label}.json")["rows"]:
                if row["var"] in ("fixed-large","fixed-small"):
                    fixed_counts[(row["mean"],row.get("error",{}).get("type","completed"))] += 1
            record = read(f"{split}-mse-{label}.json")
            assert not record["summary"]["failure_types"] and not record["summary"]["stops"]
            mse_counts += record["summary"]["complete_cases"]
        assert mse_counts == 30
        expected = Counter({("mean","completed"):20})
        for mode in ("x_0","eps"):
            expected[(mode, "completed" if label==answer["fixed_id"] else "AttributeError")] = 20
        assert fixed_counts == expected, (label,fixed_counts)
        print(label, dict(fixed_counts), f"MSE: {mse_counts}/30")
    assert answer["fixed_id"] == "A" and answer["buggy_id"] == "B"
    print("Verified blind records, original salted answer, snapshot manifests and fixed-variance counts.")

if __name__=="__main__":
    main()
