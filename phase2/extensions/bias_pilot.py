"""Read the archived EMA weights and run a small paired MNIST bias diagnostic."""
import json
import pathlib
import sys
import time

import torch
from torchvision.datasets import MNIST

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase2" / "e3"))
import ddpm_behavior as study


def load_model(version, seed, device):
    model = study.UNet(tuple(study.CONFIG["channels"])).to(device)
    weights = ROOT / "phase2/results/e3d/e3d_01/traces" / f"{version}_seed{seed}_ema.pt"
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.eval()


@torch.inference_mode()
def main():
    start = time.perf_counter()
    device = torch.device("cuda:0")
    images = MNIST(ROOT / "pilot-week1/data", train=True, download=False).data
    _, val_ids = study.run_e3.split_ids(len(images))
    x = images[val_ids[:64]].unsqueeze(1).to(device).float().div(127.5).sub(1)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(20261123)).to(device)
    alpha, sigma = study.schedule_tensors(device)
    rows = []
    samples = {}
    for seed in (17, 29, 43):
        clean = load_model("canonical", seed, device)
        biased = load_model("bias_0.01", seed, device)
        for t in (50, 500, 950):
            noisy = alpha[t] * x + sigma[t] * noise
            times = torch.full((len(x),), t, device=device)
            diff = biased(noisy, times) - clean(noisy, times)
            rows.append(dict(seed=seed, timestep=t, mean_difference=float(diff.mean()),
                             rms_after_subtracting_known_bias=float((diff-0.01).square().mean().sqrt())))
        if seed == 17:
            for label, model, shift in (("clean", clean, 0), ("clean_plus", clean, 0.01),
                                        ("biased", biased, 0), ("biased_minus", biased, -0.01)):
                generated = study.ddim_sample(lambda xt, t: model(xt, t) + shift,
                                              128, device, 5050, 100)
                samples[label] = float(generated.mean())
    result = dict(device=torch.cuda.get_device_name(device), torch=torch.__version__,
                  selected_validation_images=64, noise_seed=20261123, train_bias=0.01,
                  teacher_forced=rows, sampling_training_seed=17, sampling_noise_seed=5050,
                  sampling_n=128, ddim_steps=100, paired_sample_mean_01=samples,
                  seconds=time.perf_counter()-start)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
