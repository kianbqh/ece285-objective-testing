# E2: porting M and C1 to external libraries

Second experiment of the midterm plan (RQ2). M and C1 are connected to two libraries we did not write,
Pythae's `BetaVAE` and lucidrains' `GaussianDiffusion` (`pred_noise`). The same eight catalog errors are then
injected into each library's real loss code, and the verdicts are compared cell by cell with E1. The porting
time and code changes are logged per person and per check.

This folder holds only the **shared setup**, which is reported separately from the porting time. The adapters
in `adapters/` are empty and are written by the two of us during the timed sessions.

| File | Content |
|---|---|
| `prepare_targets.py` | Clones both libraries at pinned commits and makes a clean copy plus one copy per injected error |
| `adapter_api.py` | The interface an adapter implements; each method is tagged [M], [C1] or [both] |
| `adapters/pythae.py`, `adapters/lucidrains.py` | Empty adapters, filled in during the timed sessions |
| `run_e2.py` | Runs S-finite, M, C0, the encoder rule and C1 through an adapter on E1-style probes; summarizes against E1 |
| `TIMELOG.md` | Protocol (fill in before the first session) and the session log |
| `test_e2.py` | Checks the runner against the local catalog behind the same interface |

## Targets and injected errors

| Target | Pinned commit | Family | Where the errors go | Errors |
|---|---|---|---|---|
| Pythae | `6419e21` (2024-07-17) | VAE | `BetaVAE.loss_function`, the returned training loss | `beta_all`, `kl_omitted`, `kl_sign`, `detach_recon` |
| lucidrains | `c8155b1` (2026-09-29, v2.3.4) | DDPM | `GaussianDiffusion.p_losses`, `pred_noise` branch | `target_x0`, `reduction_sum`, `target_bias`, `detach_pred` |

Each error replaces exactly one line, defined in `prepare_targets.py`, and the diff is saved with each copy.
Pythae's logged `recon_loss` and `reg_loss` are left unchanged, so only the training loss is wrong, as in the
catalog. In lucidrains, `detach_pred` is a plain `.detach()` on the network output; unlike the catalog
version, it has no `0 * pred.sum()` term, so it is expected to raise an error at `backward`.

## Steps

1. Install the two libraries' dependencies (Pythae: `pydantic`, etc.; lucidrains: `einops`, `ema-pytorch`,
   `accelerate`, etc.) in the environment you will use, and log the time as setup.
2. Prepare the copies (git-ignored):

   ```bash
   python phase2/e2/prepare_targets.py
   ```

3. Fill in the protocol in `TIMELOG.md` and commit it.
4. Timed sessions: write the adapters. Check progress on the clean copy, for example:

   ```bash
   python phase2/e2/run_e2.py probe --target pythae --version clean --adapter adapters.pythae:Adapter --out phase2/results/e2/dev --seeds 2
   ```

5. Freeze the adapters (commit), then run every version and summarize:

   ```bash
   python phase2/e2/run_e2.py all --target pythae --adapter adapters.pythae:Adapter --out phase2/results/e2/e2_01
   ```

   ```bash
   python phase2/e2/run_e2.py all --target lucidrains --adapter adapters.lucidrains:Adapter --out phase2/results/e2/e2_01
   ```

   ```bash
   python phase2/e2/run_e2.py summarize --out phase2/results/e2/e2_01
   ```

6. Clean-code runs: run the clean version under the options a user would vary, for example
   `--settings '{"reconstruction_loss": "mse"}' '{"reconstruction_loss": "bce"}'` for Pythae. Any alarm there
   is a false alarm on unmodified code, or a place where the library departs from the textbook objective.

## Notes

- `run_e2.py probe` imports the library from the copy of the version under test, one process per version.
- For the VAE, the runner draws the reparameterization noise with `settings["latent_dim"]` columns (default 16);
  pass it in `--settings` if your configuration uses another latent size.
- The DDPM rule uses the declared linear schedule (β from 1e-4 to 0.02 over 1,000 steps), so the lucidrains
  model must be configured with `beta_schedule='linear'` and 1,000 timesteps.
- `test_e2.py` wraps our own catalog in the interface to test the runner. It is not a template for the external
  adapters, but reading it does show the interface in use, which should be disclosed with the times.
