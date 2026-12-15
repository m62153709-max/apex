# Phase III addendum (PROTOCOL.md and PROTOCOL_PHASE2.md still apply; this wins on conflict)

Mission: smarter models, not more infrastructure. Mathematical structure first (likelihoods, priors, latent states),
generic ML with extra features is not a contribution. Every experiment must say what structure it exploits and why.

## Isolation and safety (unchanged and binding)
- Code goes in `labs/<lab>/phase3/<workstream>/`. Do not edit Phase I/II modules or `apex/` (ask the director for core
  changes). Import freely. Scratch: your own folder in the session scratchpad.
- Never delete or move anything you did not create. No `rm -r` in the repo, no chflags, no git, never write
  `artifacts/ledger/`, never run `apex.daily`. `data/raw` is shared and immutable; fetch new data under new dated names via
  `apex.data.fetch`, respect licences, robots.txt, rate limits. No paid calls, no wagering content, no betting odds
  used as a forecasting target or advice. No detached processes: wait for your jobs, and monitor long ones.
- Machine: 8 cores / 16 GB shared by ~9 agents: n_jobs<=2, load only needed columns, cache fitted objects under
  `data/processed/<lab>_p3/`, never rerun an expensive job without a scientific reason.
- Statuses: only the independent auditor sets Replicated/Validated. Author statuses: Preliminary, Inconclusive, Rejected.
  Keep negative results; record them with the same care.

## Persistent state (required)
- Each workstream keeps `labs/<lab>/phase3/<workstream>/STATE.md`: what is done, running, next, and file paths of saved
  intermediate results. Save intermediate results (parquet/json) as soon as computed so an interruption loses nothing.
- Hypotheses: `research/hypotheses/phase3_<workstream>.json` (never edit another workstream's file). Report
  `research/reports/<workstream>_phase3.md`; pre-registration `research/reports/<workstream>_phase3_prereg.md` BEFORE test metrics.

## Mathematics documentation (every model)
State: observation model / likelihood, latent structure, priors (and why), estimation method (MAP, Laplace, VI, MCMC,
EM, Kalman, penalized likelihood), identifiability, computational cost (time, memory), and failure modes. Put this
in the report, in plain equations. Distinguish "conditional on playing" from unconditional distributions.

## Baselines (the Phase II lesson)
- The baseline must be tuned with the same effort as the challenger, on the same validation data, and must use the same
  information (injury/absence status, expected minutes, QB, weather, rest) unless information is the thing tested.
  Phase II baselines that ignored teammate absences exaggerated gains 2-3x.
- Always include (a) the best existing APEX model for the task and (b) the strongest simple model you can build.
  Report the challenger against both. Tune baseline hyperparameters at least as hard (grid edges are a defect).
- Ablate: which component of the new structure produces the gain.

## Data use, holdouts and multiplicity
- Research data cutoff: 2026-12-15. Do not fit or select anything on events after it; those are prospective.
- All existing test seasons have been seen. Therefore: label retrospective results "previously examined seasons";
  do not tune on them. Pre-register a frozen specification, evaluate it on test ONCE, and record in the experiment
  meta `n_variants_tried` (every configuration whose test or validation score you looked at) and `selection_data`.
  Use rolling-origin validation on seasons strictly before the test seasons for all selection.
- If you find untouched legitimately accessible history (earlier seasons than the training window, or other leagues),
  you may use it as an additional holdout: document source, licence, and that it was not used before.
- Report intervals with date/week-clustered bootstrap and note multiple comparisons (Holm over your primaries).
- Minimum effect sizes are pre-registered. A gain below the minimum is Inconclusive however significant.
- A model is never "validated" by retrospective performance on seen seasons. Promising models get a frozen spec
  (`labs/<lab>/phase3/<workstream>/FROZEN.md` with git-independent hash of code+config) and a prospective plugin proposal.

## Player/individual models
- Joint treatment of: p(participation), minutes (or snaps/workload) distribution, ability (latent, time varying), opponent,
  teammate availability, role, fatigue/workload, environment. Report both unconditional and conditional-on-playing metrics.
- Evaluate with proper scores (log score/CRPS/pinball with correct level weights via `apex.metrics`). Report
  coverage and PIT calibration. Account for correlated rows (same player, same game, same date) in intervals: cluster by game/date.

## IDs
BB-E19+ (basketball; workstream ranges: minutes E19-E28, performance E29-E38, lineup/RAPM E39-E48, NCAAM E49-E58),
NFL-E22+ (workload E22-E31, team/QB dynamics E32-E41), MLB-E20+, TEN-E17+, INT-E10+, MATH-E25+ (E25-E44).
Metadata "phase": 3.

## Prospective integration
Nothing enters `labs/*/prospective.py` or the ledger until the independent auditor has reviewed it and the director
agrees. Write a proposal (model_version, plugin changes) in your report instead.
