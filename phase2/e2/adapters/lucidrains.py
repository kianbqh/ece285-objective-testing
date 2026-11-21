"""E2 adapter for lucidrains' GaussianDiffusion (denoising-diffusion-pytorch @ c8155b1, objective 'pred_noise').
To be written by the team during the timed sessions.

Split of work (counterbalanced, midterm Section 6): one of us writes the [M] methods for Pythae and the [C1]
methods for lucidrains; the other does the reverse. Log every session in ../TIMELOG.md before starting.
See ../adapter_api.py for what each method must return.
"""
from adapter_api import DDPMAdapter


class Adapter(DDPMAdapter):
    # [both]
    def setup(self, seed, x0, noise, t, settings):
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError

    def declared_weights(self, t):
        raise NotImplementedError

    # [C1]
    def candidate_call(self, x0, noise, t):
        raise NotImplementedError

    # [M]
    def reference_loss(self, prediction, noise, t):
        raise NotImplementedError
