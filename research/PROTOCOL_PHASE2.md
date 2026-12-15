# Phase II addendum (PROTOCOL.md still applies; this wins on conflict)

## Isolation and safety
- New research code goes in `labs/<lab>/phase2/`. Do not edit Phase I modules (audited run_commands depend on them);
  import from them freely. Scratch work: your own subfolder of the session scratchpad.
- Never delete or move anything you did not create yourself. No `rm -r` inside the repo. Never use chflags.
  No git commands. Never write `artifacts/ledger/`.
- `data/raw` is shared and immutable (enforced with file flags). To refresh a source, fetch under a new dated name.
- Do not leave detached/background processes. Do not hand back until your jobs have finished and your files are
  written; if you use a background command, wait for it.
- 8 cores / 16 GB shared by ~9 agents: n_jobs<=2, load only needed columns.

## Research standards
- Metadata gets "phase": 2. IDs continue: BB-E09+, NFL-E10+, MLB-E08+, TEN-E11+, INT-E05+, REP-E01+, MATH-E25+.
- Baselines must be STRONG: a properly tuned simple model (e.g. shrunk exponentially-weighted rate x expected
  playing time; games-margin-aware Elo; QB-aware Elo), tuned on validation with the same care as the challenger.
- The Phase I test seasons have been seen. Say so in `weaknesses` whenever you reuse them; prefer keeping the newest
  season as a fresh holdout where sample allows. Only prospective results are fully clean.
- Pre-register (`research/reports/<lab>_phase2_prereg.md`) before computing test metrics.
- Distributions: use task "count" (pmf__) or "quantile" (q__) — see apex/experiment.py. A player forecast must say
  whether it is conditional on playing; a pre-game forecast needs a participation model (p_play) using only
  information available before the event. Report the unconditional case where possible.

## Prospective plugin: `labs/<lab>/prospective.py` (see apex/daily.py docstring)
forecasts() must: refresh inputs, use your best AUDITED or pre-registered validation-selected models, return records
with all apex.ledger.REQUIRED keys plus "kind" ("game"|"player") and "lab" (your folder name), for events that have
not started (within ~7 days). model_version must differ from Phase I (e.g. "nba-v2.0") and change whenever the model
changes. experiment_id names the backtest supporting it; put its audit status (or "unaudited") in limitations.
Game event_id: "nba-<espn id>", "ncaam-<espn id>", nflverse game_id for NFL. Player event_id: "<game event_id>:p<player id>".
Game distribution: {p_home, margin_mean, margin_sd, margin_q05, margin_q95, total_mean, total_sd}.
Player distribution: {"p_play": x, "<stat>": {mean,q05,q10,q25,q50,q75,q90,q95}, ...}; stat names e.g. pts, reb, ast,
min, fg3a, fg3m, pass_yds, rush_yds, rec_yds, rec. For comparison of models put alternative p_home values in
factors.alternative_p_home. outcomes(pending) returns (event_id, {"played":bool,"<stat>":value}, source).
forecasts() should finish in under 15 minutes (cache fitted work under data/processed/). The ledger is kept
compact: at most ~200 player records per sport per day (highest expected playing time first).
Test with `uv run python -c "from apex import daily; r=daily.run_plugin('<lab>','forecasts'); print(len(r), r[:2])"`
— do NOT record to the ledger yourself; the director runs the cycle.
