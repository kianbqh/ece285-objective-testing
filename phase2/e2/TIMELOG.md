# E2 time log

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
