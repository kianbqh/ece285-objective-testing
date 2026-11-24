# External adapter work record

The [November protocol](AI_ASSISTED_PROTOCOL.md) was frozen at `1c21230` before either adapter was implemented. Two Codex workers developed the two adapters in parallel. The implementation and runner were frozen at `2079772` before the ten-seed GPU runs. Both workers had access to the original E1 catalog, the prepared runner and the two pinned libraries. Human active minutes and a counterbalanced human comparison were unmeasured.

| Target | Observed agent activity window (Pacific, Nov 23) | Adapter source lines | Shared / method-specific work | GPU worker process time |
|---|---|---:|---|---:|
| Pythae | Source inspection 20:45:12 through clean/native checks by 20:49:17 | 64 | Shared native forward, fixed noise, same-forward posterior capture. C1 changes beta and selects encoder/decoder parameters. M applies an independent reconstruction convention and shared independent KL helper | 30.36 s for 60 probes |
| lucidrains | Source inspection 20:45:19 through one-seed CPU/native backward by 20:49:53 | 36 | Shared native forward, fixed timesteps/noise, output capture and time-embedding dtype bridge. C1 additionally observes the denoiser input. M reuses the independent epsilon-MSE helper | 44.77 s for 50 probes |

Source lines omit blanks and comment-only lines and include docstrings. The two agent windows overlap and include setup waits. GPU process time sums five sequential worker lifetimes per library and includes startup and I/O. Values describe engineering work and machine runtime for these two cases. Installation and source preparation were shared. The code in each adapter serves several checks, so these measurements do not estimate separate human minutes saved by C1 or M. The unchanged E1 rules and mathematical reference are shared across both targets. [Raw worker times](../results/e2/external_20261123)

# Proposed human protocol (October, unexecuted)

Fill in one row per working session **while** you work (start and end times from the clock, not from memory).
Active minutes exclude breaks. Shared setup (installing the library, preparing targets, reading this repo's
own code) goes in its own rows with check = `setup`, so it can be reported separately from the porting time.

Before the first session, fill in the protocol section below and commit it; do not change it afterwards.

## Protocol (fill in before the first timed session)

- **Success criterion for an adapter:** on the `clean` copy, the check passes on all 10 seeds with the default
  settings, and on each injected copy it gives the E1 verdict for that bug (Table 1). An adapter is "done" when
  the criterion is met or after ____ active minutes, whichever comes first.
- **Assignment (counterbalanced):** ____________ ports M to Pythae and C1 to lucidrains; ____________ ports C1 to
  Pythae and M to lucidrains. Order of the two sessions per person: ____________.
- **Allowed help:** the target library's docs and source, this repository, general web search. Not allowed: the
  other person's adapter for the same target, AI-generated adapter code. (Disclose anything else used.)
- **Prior exposure to disclose:** both of us read research notes that summarize parts of both libraries'
  source (loss code, call signatures, defaults) before the sessions; Claude prepared the injected copies and the
  runner. These shorten the sessions, so the times are a lower bound for a new user.
- **Frozen at:** commit ________ of this repository; targets as in `targets/targets.json`.

## Sessions

| Date | Person | Target | Check (M / C1 / setup) | Subtask (read, write, debug, run) | Start | End | Active min | Notes / blockers |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## After freezing each adapter

| Target | Check | Adapter lines (non-blank, non-comment) | Library internals touched | Options changed from defaults | Conventions the reference had to match | Checks skipped and why |
|---|---|---|---|---|---|---|
| pythae | M | | | | | |
| pythae | C1 | | | | | |
| lucidrains | M | | | | | |
| lucidrains | C1 | | | | | |
