# NFL Phase IV player workstream STATE (2026-12-16)

Report `research/reports/nfl_player_phase4.md`; pre-registration `research/reports/nfl_player_phase4_prereg.md`; hypotheses `research/hypotheses/phase4_nfl_player.json`.
Experiments saved: NFL-E40 (season win-total calibration, Phase III gap), E42-E48 (structural vs ctx baseline per stat), E49 (ctx vs tuned pooled), E50 (opponent adjustment pooled), E51 (simulator joint vs copula), E52 (copula/mixture vs independence, L0 + L1 in text), E53 (key-number out-of-era replication). E38 (OL/pass-rush) not done, E41 unused.
Frozen: `FROZEN_info.md`, `FROZEN_keynum.md`, `FROZEN_dep.md`, `FROZEN_prod.md` (production nfl-v2.0 hash only), hash listings in `frozen/<name>/FROZEN_HASHES.json`.
One-look guards: `data/processed/football_p4/keynum_look_done.json`, `l1_dep_look_done.json` (do not rerun `keynum final` or `l1_dep final`).

## DONE (all steps resume-safe; intermediates under data/processed/football_p4/)
1. ctx baseline tuning on 2018-21: `uv run python -m apex.resources run --name nfl_p4_tune -- uv run python -m labs.football.phase4.player.ctxbase tune` -> ctx_config.json, tune.log
   (ctx_config_run1_superseded.json = first run with narrower grids; superseded because alpha grids hit edges; both counted in n_variants).
2. opponent states `python -m labs.football.phase4.player.oppstate` -> opp_states.parquet, opp_ref.json; tuning `... oppadj tune` -> opp_config.json.
3. test/validation variant CRPS cache: `... apex.resources run --name nfl_p4_info -- uv run python -m labs.football.phase4.player.run_info` -> preds/*.npz (skips finished).
4. analysis + experiments E42-E50: `... apex.resources run --name nfl_p4_report -- uv run python -m labs.football.phase4.player.report_info` -> info_results.json.
5. dependence L0: `... dependence` -> dep_l0_results.json, dep_test_cells.parquet; simulator joint `... dep_sim` -> dep_sim_results.json; L1: `... l1_dep fit` then `final` (done once) -> dep_l1_results.json.
6. key-number: `... keynum fit` (2008-17 ratios + 2018-21 code check) then `final` (done once, 2000-02) -> keynum_final_2000_02.json; experiments `... save_dep_key` (E51, E52, E53); E40 `... e40_season`.
7. freeze: `... freeze_specs info|keynum|dep|prod`.

## Not done / next
E38; real season Monte Carlo (E40 full); opponent-adjusted player history; archived forecast weather and timestamped injury snapshots (information timing can only be bounded);
a game-script forecaster (the largest unexploited information: oracle margin worth up to 3.5% on carries/rush yds); independent audit of all of the above. Nothing proposed for prospective.py or the ledger.
