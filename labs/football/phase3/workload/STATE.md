# nfl_workload STATE (Phase III, NFL-E22..E31)
Intermediates: data/processed/football_p3/workload/
- DONE: data layer (data.py): log_states, rows (123,051; 2026 wk14 excluded), team_games, event_counts. Leak test passed (leak.py -> leak_test.json: permuting all post-2023-10-01 outcomes changes no pre-cutoff state/team/row column).
- DONE: baseline tune on validation 2018-21 (baseline.py -> baseline_config.json), wide half-life grid 1..48.
- NEXT: structural model (model.py), prereg, val selection, frozen test, E22..E31 save, hypotheses, report.
- 2026-12-15 resumed after usage limit. Done since: model.py (structural simulator), run.py (simulate/score), baseline tuned (baseline_config.json; hl grid 1..48).
- RUNNING/NEXT: `run.py base val` (sim_base_{season}.parquet saved per season, resumable), then variants on val, prereg, frozen test, save NFL-E22+.
- Val selection done: sf=0 frozen (2 structural configs tried on val). Prereg written (research/reports/nfl_workload_phase3_prereg.md). hypotheses file written.
- RUNNING: frozen test sims tag `final` (sim_final_{2022..2026}.parquet, pairs_final_*), then ablation tags no_absence,no_lim,no_qb,no_script,frailty_on. Then experiments.py saves NFL-E22..E31, report.
- 2026-12-15 DONE: NFL-E22..E31 saved (research/experiments/, artifacts/predictions/), final_results.json, hypotheses (phase3_nfl_workload.json), report research/reports/nfl_workload_phase3.md. Remaining: auditor review only. No FROZEN.md/prospective proposal (nothing clears minimum vs tuned except pass attempts).
