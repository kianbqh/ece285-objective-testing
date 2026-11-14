"""E2 adapter for Pythae's BetaVAE (benchmark_VAE @ 6419e21). To be written by the team during the timed sessions.

Split of work (counterbalanced, midterm Section 6): one of us writes the [M] methods for Pythae and the [C1]
methods for lucidrains; the other does the reverse. Log every session in ../TIMELOG.md before starting.
See ../adapter_api.py for what each method must return.
"""
from adapter_api import VAEAdapter


class Adapter(VAEAdapter):
    # [both]
    def setup(self, seed, x, noise, settings):
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError

    # [C1]
    def forward_at_beta(self, beta):
        raise NotImplementedError

    def encoder_parameters(self):
        raise NotImplementedError

    def decoder_parameters(self):
        raise NotImplementedError

    # [M]
    def candidate(self):
        raise NotImplementedError

    def reference_loss(self, outputs):
        raise NotImplementedError
