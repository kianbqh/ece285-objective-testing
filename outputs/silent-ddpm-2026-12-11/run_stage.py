"""Run both opaque versions in separate processes, in the locked configuration."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parents[1] / "pilot-week1/.venv/Scripts/python.exe"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["discovery","holdout"])
    args = parser.parse_args()
    cfg = json.loads((HERE/"02-config-lock.json").read_text(encoding="utf-8"))["selected"]
    if args.stage == "holdout" and not (HERE/"04-discovery-lock.json").is_file():
        raise RuntimeError("Freeze the blind discovery diagnosis before starting holdout")
    seeds = ["109","227"] if args.stage == "discovery" else ["463"]
    for label in ("A","B"):
        subprocess.run([str(PYTHON),"-u",str(HERE/"train_pair.py"),"--label",label,"--seed",*seeds,
                        "--objective",cfg["objective"],"--min-snr","on" if cfg["min_snr"] else "off"],check=True)
    stage = "discovery" if args.stage == "discovery" else "all"
    filename = "04-discovery-metrics.json" if stage == "discovery" else "05-all-metrics.json"
    subprocess.run([sys.executable,str(HERE/"compare_runs.py"),"--stage",stage,"--output",str(HERE/filename)],check=True)


if __name__ == "__main__":
    main()
