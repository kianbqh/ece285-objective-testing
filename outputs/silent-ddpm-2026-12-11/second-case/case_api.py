"""Common black-box interface for the second DDPM pair."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import torch


class _RNG:
    def __init__(self):
        self.forced = None

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn_like(self, value):
        if self.forced is not None:
            return self.forced.to(value)
        return torch.randn_like(value)


class _Predictor:
    def __init__(self, fn, channels):
        self.fn = fn
        self.init_conv = [SimpleNamespace(weight=SimpleNamespace(shape=(1, 32 + channels)))]

    def eval(self):
        if hasattr(self.fn, "eval"):
            self.fn.eval()
        return self

    def __call__(self, x, t, labels):
        return self.fn(x, t, labels)


class _Case:
    def __init__(self, label, steps, beta_start, beta_end, device, schedule):
        if label not in ("A", "B"):
            raise ValueError("label must be A or B")
        self.device = torch.device(device)
        self.rng = _RNG()
        payloads = Path(__file__).resolve().parents[3] / ".local/silent-ddpm-20261211/backup-sealed"
        scope = {"torch": self.rng, "nn": torch.nn, "DEVICE": self.device}
        path = payloads / (label + ".py")
        exec(compile(path.read_bytes(), "<anonymous_ddpm>", "exec"), scope)
        self.native = scope["DiffusionModel"](steps, beta_start, beta_end, schedule)
        self._step = scope["instrument_step"]
        self._loss = scope["instrument_loss"]
        self.betas = self.native.betas
        self.alpha_bar = self.native.alphas_cumprod

    @contextmanager
    def _noise(self, z):
        previous = self.rng.forced
        self.rng.forced = z
        try:
            yield
        finally:
            self.rng.forced = previous

    def forward_noise(self, x0, t, noise=None):
        with self._noise(noise):
            return self.native.add_noise(x0, t)

    def loss(self, prediction, target):
        return self._loss(prediction, target)

    @torch.no_grad()
    def step(self, x, t, eps, noise=None):
        labels = torch.zeros(len(x), dtype=torch.long, device=x.device)
        with self._noise(noise):
            return self._step(self.native, lambda *args: eps, x, int(t), labels, self.device)

    @torch.no_grad()
    def sample(self, predictor, batch, channels=1, condition=0, seed=0):
        if channels not in (1, 3):
            raise ValueError("upstream sampler expects 1 or 3 channels")
        devices = [self.device] if self.device.type=="cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            return self.native.sample(_Predictor(predictor, channels), self.device, condition, batch)


def build(label, steps=1000, beta_start=0.0001, beta_end=0.02, device="cpu", schedule="linear"):
    return _Case(label, steps, beta_start, beta_end, device, schedule)
