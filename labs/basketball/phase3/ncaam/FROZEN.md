# FROZEN spec bb_ncaam (spec_id bb_ncaam_kf_v1; candidate model_version "ncaam-v3.0-kf", NOT in any plugin)
Frozen 2026-12-15 (UTC, see FROZEN_HASHES.json). Prereg: research/reports/bb_ncaam_phase3_prereg.md.
Training window end: data through 2026-12-14T01:00Z tip-offs; hyper-parameter selection data: seasons 2011-2022 (objective 2017-2022).
n_variants_tried: 669. Primary metric: log loss (win), CRPS (margin). Baselines: phase1 logit_full / ridge_full; elo_tuned.
Hyper-parameters: data/processed/basketball_p3/ncaam/tune_kf.json (best obj), tune_elo.json, tune_kfp.json, tune_rho_c (0.5).
The spec hash is in FROZEN_HASHES.json (apex.freeze.freeze over code files + tune json files).
Spec hash 6cf10690bf0cda893235cd923825d9cbf45ac0d58a0929300d090ab770d409da (manifest line included; manifest is append-only shared and may drift).

## Re-freeze for shadow candidate (model_version ncaam-v3.0-kf), 2026-12-15T23:24:47.612465+00:00
Shared manifest EXCLUDED (it drifts). Includes run_holdout.py, evalkit.py, analysis.py, shadow.py, tests. Spec hash: 20ae1cae29e7c792a666acc36ca98f18115db7357d0464b9b6d4dadc210d2622 (refreeze_shadow/FROZEN_HASHES.json). Saved experiments untouched. Shadow-only per audit; plugin not modified.
