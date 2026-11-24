"""Regression test for optimizer-specific DDPM comparison and truncated traces."""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import summarize_e3d


def test_sgd_pairs_with_sgd_and_short_trace_has_no_verdict(tmp_path, monkeypatch):
    run = tmp_path / "input"
    out = tmp_path / "summary"
    (run / "traces").mkdir(parents=True)
    rows = []
    for seed in (17, 29):
        for version, level in (("canonical", 1.0), ("sgd/canonical", 10.0), ("sgd/reduction_sum", 10.0)):
            n = 4 if (version, seed) == ("sgd/reduction_sum", 29) else 250
            rows.append({"version": version, "seed": seed, "history": [], "train_seconds": 0.0})
            np.savez(run / "traces" / f"{summarize_e3d.tag(version, seed)}.npz", declared_loss=np.full(n, level))
    (run / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(summarize_e3d, "plot", lambda *args: None)
    summarize_e3d.main(run, out)

    result = {r["version"]: r for r in json.loads((out / "e3d_summary.json").read_text())}
    assert result["sgd/canonical"]["separation_status"] == ["reference", "reference"]
    assert result["sgd/reduction_sum"]["separation_reference"] == "sgd/canonical"
    assert result["sgd/reduction_sum"]["separation_status"] == ["never", "too short"]
    assert result["sgd/reduction_sum"]["declared_separation"] == [None, None]
    assert not (run / "e3d_summary.json").exists()
