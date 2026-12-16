# MLB Phase IV state (2026-12-16): event-level game simulator MLB-E26..E29 (+ 1990s team-level check)
Protocol: research/PROTOCOL_PHASE4.md. Pre-registration: research/reports/mlb_tennis_phase4_prereg.md (amendments in section 5). Report: research/reports/mlb_tennis_phase4.md.
Pipeline (all heavy jobs through `uv run python -m apex.resources run --name <n> -- <cmd>`; every stage skips finished outputs):
1. `labs.baseball.phase4.build`      refit MLB-E25 dyn_full (same code, hp.json), save W1, posterior snapshots (states_b/p.npz). Check: reproduces saved P_dyn_full exactly (check.json).
2. `labs.baseball.phase4.trans`      base-out transitions (990,596 blocks 2016-21), pitch-count pmfs, starter/reliever exit hazards -> parts.pkl
3. `labs.baseball.phase4.run_sims prep`   per-game tables (games_val.npz, games_test.npz): lineups (actual / projected), starters (actual / last-5 rotation), bullpen composites
4. `... run_sims select` -> `... evaluate select` writes config.json (u, sigma_g chosen on validation 2022-23)
5. `... run_sims val` (validation sims of four information variants) ; freeze (FROZEN.md) ; `... run_sims test` ; `... evaluate test` (refuses a second run: test_results.json)
6. 1990s: `labs.baseball.phase4.era90 val|test` (game logs only; event files for 1990s are NOT on disk).
Intermediates: data/processed/mlb_p4/ (plays.parquet cache, sim_*.npz, games_*.npz, config.json, test_results.json, era90_*.json).
Data facts: event csvs on disk for 2005, 2011-2014 (replication labs only) and 2015-2026; 1990-99 only game logs (gl1990-gl1999). 1990s csvs exist upstream (HEAD 200) but were not fetched.

DONE (2026-12-16): all stages run; test evaluated once (data/processed/mlb_p4/test_results.json); MLB-E26..E29 saved (E26 Rejected, E27/E28 Inconclusive, E29 Rejected);
1990s check era90_test.json / era90_test_cmp.json (Q1, Q2 worse than NegBin). Report research/reports/mlb_tennis_phase4.md. Hypotheses research/hypotheses/phase4_mlb_tennis.json.
Tennis TEN-E27/E28 saved (Inconclusive). NOT DONE: independent audit; no prospective plugin; 1990s event files not fetched.
