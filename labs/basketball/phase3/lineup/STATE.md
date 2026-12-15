# bb_lineup STATE (updated)
## Data question settled
Lawful source: sportsdataverse espn_nba_pbp (ESPN-derived, CC-BY-4.0) already in data/raw/nba/espn_nba_pbp (2027 file fetched once). stats.nba.com not used.
Stints rebuilt (stints.py) -> data/processed/basketball_p3/stints_<s>.parquet, validation_<s>.parquet. 2018-2020 ~72% games usable, 2021+ ~98%, 2016-17 unusable.
## Done
obs.py -> obs_monthly.pkl; boxfeat.py -> boxfeat.pkl; tune.py (ridge: best hl=24 lam=3000, stint gain 0.71% vs null);
base_cache.py -> tf_wowy_*.parquet (Phase II WOWY baselines; variant 20_180_9 missing/not needed unless rerun) and game_frame_h1.parquet.
Prereg written: research/reports/bb_lineup_phase3_prereg.md.
## In progress / next
tune2.py (bpm lam2 grid done: lam2=3000 best 3945.55; Kalman staged tuning) -> rapm_choice.json; then freeze.py (paths.pkl); exp_team3.py (BB-E39..E45); interact.py (E46); hypotheses; report.
Run with OMP_NUM_THREADS=1 (machine oversubscribed).

## FINAL (all done)
Experiments saved: BB-E39, E40, E41, E42, E46. Report: research/reports/bb_lineup_phase3.md. Hypotheses: research/hypotheses/phase3_bb_lineup.json.
All primaries Inconclusive; RAPM does not beat tuned WOWY on test. No FROZEN.md / prospective proposal (not warranted).
