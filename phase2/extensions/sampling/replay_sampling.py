"""Recreate the first DDIM batch of two formal arms and check the saved digests."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from run_sampling import DEFAULT_OUT, N_STEPS, NOISE_SEED, dump, e3, load_model, read, tensor_sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(4)
    results = []
    with torch.inference_mode():
        for key in ("s17_clean", "s43_0.03_diagnosed_minus"):
            row = read(args.out/"rows"/f"{key}.json")
            model = load_model(row["checkpoint"], row["seed"], torch.device(args.device))
            shift = row["prediction_shift"]
            predictor = model if shift == 0 else lambda x, t: model(x, t) + shift
            images = e3.ddim_sample(predictor, 1000, torch.device(args.device), NOISE_SEED, N_STEPS)
            digest = tensor_sha(images[:64])
            results.append(dict(key=key, replay_sha256=digest, archived_sha256=row["first64_float_sha256"],
                                identical=(digest == row["first64_float_sha256"])))
    pairs = []
    for dose in ("0.01", "0.03"):
        for seed in (17, 29, 43):
            known = read(args.out/"rows"/f"s{seed}_{dose}_known_minus.json")
            diag = read(args.out/"rows"/f"s{seed}_{dose}_diagnosed_minus.json")
            pairs.append(dict(seed=seed,dose=dose,
                              same_shift_float32=bool(np.float32(diag["prediction_shift"]) ==
                                                      np.float32(known["prediction_shift"])),
                              same_first64_float_images=(diag["first64_float_sha256"]==known["first64_float_sha256"]),
                              fd_difference=diag["feature_fd"]-known["feature_fd"],
                              pixel_mean_difference=diag["pixel_mean"]-known["pixel_mean"]))
    canonical = (args.out/"manifest.json").read_text(encoding="utf-8").encode("utf-8")
    dump(args.out/"replay.json", dict(manifest_lf_sha256=hashlib.sha256(canonical).hexdigest(), replay=results,
                                      independently_sampled_known_vs_diagnosed=pairs))
    if not all(r["identical"] for r in results):
        raise RuntimeError("At least one replay differs. Inspect replay.json.")
    print(f"{len(results)} fresh-batch replays matched; compared {len(pairs)} paired correction runs.")


if __name__ == "__main__":
    main()
