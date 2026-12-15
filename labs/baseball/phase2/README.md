# MLB Phase II: player distributions

Research code only. There is no `prospective.py`: it is the off-season. Nothing here is betting advice.

## Reproduce the backtest (repo root)

    uv run python -m labs.baseball.phase2.download    # Chadwick ids, day-ahead weather forecasts (2024-2026)
    uv run python -m labs.baseball.phase2.pamodel     # PA models, MLB-E15 (about 4 GB RAM)
    uv run python -m labs.baseball.phase2.players     # MLB-E08..E14, E19
    uv run python -m labs.baseball.phase2.team        # MLB-E16, E17
    uv run python -m labs.baseball.phase2.weather     # MLB-E18
    uv run python -m labs.baseball.phase2.leakage     # future-data scrambling test
    uv run python -m labs.baseball.phase2.report      # statuses, hypotheses, export, report

Needs the Phase I raw data and `data/processed/mlb/game_features.parquet` (`labs.baseball.download`, `features`).

## Producing forecasts in 2027

**What is missing first.** All in-season state here comes from Retrosheet season files, which are published after
a season. They cannot update daily. Before any 2027 forecast an adapter must be written and tested that turns MLB
Stats API game feeds (`/api/v1.1/game/{gamePk}/feed/live`) into the three tables used here: plate appearances
(`data.plate_appearances`), batting lines (`data.batting`) and starting pitchers (`participation.team_games`),
with MLBAM ids mapped through the Chadwick register (`data.idmap`). Check the adapter by rebuilding 2026 from the
API and comparing it with Retrosheet. This adapter does not exist yet.

**Daily procedure once it does.**
1. Fetch yesterday's game feeds and Statcast pitches under new dated file names (`apex.data.fetch`).
2. Fetch today's schedule with probable pitchers
   (`/api/v1/schedule?sportId=1&date=YYYY-MM-DD&hydrate=probablePitcher,venue`) and archive it with its
   retrieval time. Do not forecast a game whose start time has passed.
3. Fetch day-ahead or current forecasts from Open-Meteo (`/v1/forecast`), convert with the mapping stored in
   `MLB-E18` metadata, and use venue azimuth from the park table.
4. Append one empty row per scheduled team-game so the as-of functions compute state "before today":
   `participation.candidates` (p_start), `workload.starts_table` (batters faced), `Rates.features` (PA rates).
5. Predict with the fitted `data/processed/mlb/phase2/pamodel.pkl`, then `players.stat_pmf` (hits, walks, total
   bases), `players.strikeout_pmf` (starter K, conditional on starting) and, after lineups post,
   `players.simulate_hits` (team hits).
6. Record through `apex.ledger.record` only, with `model_version` "mlb-v2.0" and the experiment id and its audit
   status in `limitations`. State whether the lineup was posted and whether the player forecast is unconditional
   (`p_play` = p(start)) or conditional.

**Before opening day.** Refit on 2016-2026 only if pre-registered; otherwise keep the 2021-trained weights and
refresh the rate states. Rebuild the candidate set from 2027 opening-day rosters: the "started in the previous 15
team games" rule misses every off-season move until that player's first game, so early-April player forecasts
from this code should not be issued unadjusted.
