# bb_minutes STATE (BB-E19..E28)
Data: Phase II research frames (data/processed/basketball/phase2/research_frame_h{1,6,24}.parquet, read-only), cached
player log + features under data/processed/basketball_p3/minutes/.
## Done
- data.py (player log, Kalman role state, workload), features.py (feat_h1.parquet), play.py (EB hierarchical features, GLM),
  minutes.py (conservation slack + two-regime logit-normal mixture, analytic gradient checked).
- Kalman grid on val 2023-24 (42 configs): q=3, r=40, kappa=3, clip=2.5 (MAE 4.955 vs best EW 5.016).
- Participation val round 1 (play_val.json): structured GLM 0.2369 vs logit+absences 0.2924, Phase II xgb 0.2324,
  xgb+EB/workload feats 0.2216 (20 variants).
## Running / next
- play_val2.json (boosted learner on EB feats, noEB ablation); then horizon two-stage; minutes val; prereg; test once.
- RESUME: play_oof.parquet missing (job killed); rerun play_oof 900 7 0.02 then min_val, prereg, test. n_jobs=1.
- FROZEN.md/frozen_cfg.json written. val: mix 2.5435 vs B2 2.5665 (unc CRPS). Next: final_run predict -> save.
- final_run predict DONE (final_*.parquet). Next: final_run save, hypotheses, report.
- DONE: BB-E19 (Preliminary), E20/E21 (Inconclusive) saved; hypotheses + report written. Horizon not run.
- SHADOW: shadow.py + tests/test_bb_minutes_shadow.py + shadow_dryrun.py done; re-frozen (FROZEN.sha256).
