"""Read the four coder cases and two diagnostic examples. With --live, recompute the fitted coefficients."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--data-root", type=Path, default=ROOT / "pilot-week1" / "data")
    args = parser.parse_args()
    pilot = ROOT / "pilot-week1/results/coder_pilot/evaluation.json"
    rows = json.loads(pilot.read_text(encoding="utf-8"))["rows"]
    print("Archived coder outputs on the batch-four fixture")
    for row in rows:
        if row["primary"]:
            print(row["task_id"], row["family"], row["execution"],
                  "C0=" + row["contract"]["result"]["status"],
                  "M=" + row["math_baseline"]["result"]["status"])

    print("\nFitted gradient coefficients on two controlled cases")
    if args.live:
        sys.path.insert(0, str(ROOT / "phase2/followup"))
        import common
        import diagnose
    else:
        path = ROOT / "phase2/results/followup/followup_01/a4_diagnosis.json"
        saved = json.loads(path.read_text(encoding="utf-8"))["rows"]
    for family, case in [("vae", "kl_omitted"), ("ddpm", "target_bias")]:
        seed = 70000
        if args.live:
            probe = common.probe(family, "a", case, seed, common.load_dataset(family, args.data_root))
            result = diagnose.diagnose_vae(probe) if family == "vae" else diagnose.diagnose_ddpm(probe)
            message = diagnose.describe(family, result["label"], result["coefficients"])
        else:
            result = next(r for r in saved if (r["family"],r["case"],r["impl"],r["seed"]) == (family,case,"a",seed))
            message = result["diagnosis"]
        print(f"{family}, seed {seed}: {message}. Relative fit residual {result['fit_residual']:.2g}.")


if __name__ == "__main__":
    main()
