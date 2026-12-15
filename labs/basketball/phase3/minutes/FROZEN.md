# bb_minutes frozen specification (written before the test-season run of final_run)
- Participation: xgboost n=900, depth 7, lr 0.02, min_child_weight 50, subsample 0.8, colsample 0.8, lambda 5, on play.xgb_frame features
  (Phase II PPLAY + workload + Kalman state + EB hierarchical rates). Walk-forward training seasons 2019..s-1. Status Out capped at 0.01.
- Kalman role state: q=3, r=40, kappa=3, clip=2.5. EB tau=6.
- Minutes mixture: ridge role alpha 30, ridge lam 1e-4, slack + game script + workload + Phase II vacancy features, T = mean team minutes in training.
- B2 baseline: start 2020, 30 bins, ridge alpha 10 (validation plateau 2.566-2.567 over 18 configs).
- Hash: sha256 of the final_run.py, play.py, minutes.py, mrun.py, data.py, features.py and frozen_cfg.json is printed by `shasum -a 256`.
5063bd95baa49da659c7fdbb298b359ecd385c1244659f0a5d08fb03926d24fd  labs/basketball/phase3/minutes/final_run.py
5c18586e9e702f14c2a89889c3912e42ba56995d661f493c948524d29e114df3  labs/basketball/phase3/minutes/play.py
a8310a27c61e07736af657a6f66acd24841452446ef27f10ef90f75b36b4d6c0  labs/basketball/phase3/minutes/minutes.py
a652053d9d00a90fd66b9bc935b6e29b6ff1b172b9411b4e800e86853f9056fd  labs/basketball/phase3/minutes/mrun.py
a6c437c434f01e884d6977d741d6c11ae24a0172977409185e8145d6405bbcd1  labs/basketball/phase3/minutes/data.py
67ff1768f222fc12505020deb52e61c99ae993aed01a99de4933b9870b74a0cf  labs/basketball/phase3/minutes/features.py
971a634856e539798750e55e3ae1e8233732fe0f71223e057b8673ace754ff9f  data/processed/basketball_p3/minutes/frozen_cfg.json

## Re-freeze for shadow mode (2026-12-15, after audit D2)
Exact participation config (BB-E19 hb_xgb): XGBClassifier n_estimators=900, max_depth=7, learning_rate=0.02, min_child_weight=50,
subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=1, random_state=apex.SEED, tree_method=hist (play_val2.gbm); OOF probabilities from
`play_oof 900 7 0.02`. Note: ablation hb_noEB used (700, 6, 0.03), a different config, as the audit observed.
Code change since the first freeze: play.eb_features gained an optional `update` mask (default None = identical behaviour) for production
(upcoming rows must not update state). Saved experiment files were not altered. Hashes of ALL files in this directory (including play_oof.py,
play_val.py, play_val2.py, min_val.py, shadow.py), frozen_cfg.json and tests/test_bb_minutes_shadow.py: `FROZEN.sha256`.
