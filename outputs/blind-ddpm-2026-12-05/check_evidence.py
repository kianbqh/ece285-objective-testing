"""Verify this local pre-reveal ledger from the saved bytes, using the standard library."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent

def parse(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))

def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()

def clock(value):
    return datetime.fromisoformat(value[:26] + '+00:00')

if __name__ == "__main__":
    pre = parse("01-protocol-lock.json")
    middle = parse("02-discovery-lock.json")
    final = parse("04-blind-verdict.json")
    assert pre["sha256"] == sha("01-protocol.md")
    assert middle["discovery_hash"] == sha("02-discovery.json")
    assert middle["runner_hash"] == sha("run_blind.py")
    for f, checksum in final["files"].items():
        assert sha(f) == checksum, f
    discovery, holdout = (parse(f) for f in ("02-discovery.json", "03-holdout.json"))
    for r in (discovery,holdout):
        assert r["git_pin"] == final["upstream_commit"]
        for f in ("blind_ref.py", "01-protocol.md", "run_blind.py"):
            assert r["code_sha256"][f] == sha(f)
        assert r["code_sha256"]["estimator.py"] == sha("../../phase2/extensions/diagnostic/estimator.py")
    assert clock(pre["recorded_utc"]) < clock(discovery["utc"]) < clock(middle["utc"]) < clock(holdout["utc"]) < clock(final["sealed_utc"])
    n=[c for k in (discovery,holdout) for b in k["batches"] for c in b["checks"]]
    assert len(n)==80 and all(c["passed"] for c in n)
    assert parse("native_unet.json")["outcome"]=="pass"
    print("All pre-reveal file hashes, stage order, 80 main checks and the native U-Net result verified.")
