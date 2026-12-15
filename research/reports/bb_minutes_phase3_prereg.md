# bb_minutes Phase III pre-registration (written 2026-12-15, before any test-season metric of Phase III models)

Status of data: research data cutoff 2026-12-15. Seasons 2025-2027 (test) were already scored in Phases I-II: all results are
"previously examined seasons", not fresh evidence. Selection used ONLY validation seasons 2023-2024 (walk-forward). No test
metric of any Phase III model had been computed when this file was written (the test script does not exist yet).
`n_variants_tried` and `selection_data` are recorded in each experiment's meta.

## Population and splits
Identical to Phase II (BB-E09/E15): all candidate player-games, h=1 information, one row per player-game
(`one_row_per_player`), unconditional (did-not-play = 0 minutes) and conditional-on-playing. Walk-forward by season:
participation trained 2019..s-1; minutes models trained 2020..s-1 (need out-of-fold p for the conservation slack).
Validation 2023-24, test 2025-27.

## Models
- Participation (BB-E19): primary `hb_xgb` = boosted learner on Phase II features + workload + Kalman role state + empirical-Bayes
  (beta-binomial) player/class/team availability rates (hierarchical features). Baselines (both reported): (a) Phase II xgb
  (BB-E09 `xgb`, stored predictions); (b) tuned logistic on status, recency AND teammate absences (`logit_absence`).
  Also reported: structured class-interacted hierarchical logistic (`hb_glm`), and `hb_noEB` (ablation).
  Frozen config chosen on validation: xgb n=900, depth 7, lr 0.02 (grid edge on depth/trees; gains across the grid <0.0005).
- Minutes (BB-E20 unconditional quantile CRPS, levels .025,.05,.1,.25,.5,.75,.9,.95,.975, corrected level weighting of
  apex.metrics; BB-E21 conditional on playing): primary `mix_full` = Kalman/EW role state -> conservation slack
  (team-level logistic allocation of ~240 minutes given availability p) -> two-regime logit-normal mixture with
  game-script and workload terms. Baselines (both): (a) Phase II `minutes_boost` stored quantiles (BB-E15, unconditional only);
  (b) `B2` strongest simple model: tuned ridge on EW/Kalman minutes + teammate-absence + status + rest/workload features with
  binned empirical residual quantiles (grid over train start, bins, ridge alpha, tuned on validation).
  Same availability p enters all unconditional scores of the Phase III models; mix_full is also scored with Phase II's p to isolate the minutes
  model from the participation model.
- Ablations on validation and test: remove slack, remove game script, remove workload, single regime (no mixture), homoscedastic,
  Phase II vacancy features instead of slack.

## Primaries, minimum effects, inference
| id | metric | primary vs baseline | minimum effect |
|---|---|---|---|
| BB-E19 | log loss | hb_xgb vs Phase II xgb and vs logit_absence | 0.005 |
| BB-E20 | unconditional quantile CRPS | mix_full vs B2 (and vs Phase II minutes_boost) | 0.05 |
| BB-E21 | conditional quantile CRPS | mix_full vs B2 | 0.05 |
Date-clustered paired bootstrap (apex.metrics.paired_bootstrap), Holm over these three primaries (the comparison with B2 /
logit_absence, the stronger of the two baselines, is the decision comparison). A gain below the minimum is Inconclusive.
Secondary: coverage of the 80% interval, PIT histogram (conditional), horizon (6h/24h) log loss of direct vs two-stage report model (BB-E22).
Author statuses only (Preliminary / Inconclusive / Rejected). No prospective plugin changes.

## Hypotheses
H-M1 conservation structure improves minutes distribution over teammate-absence regression; H-M2 mixture/game-script
sharpen the conditional distribution; H-M3 hierarchical EB features improve p_play beyond generic boosting; H-M4 modelling the
report-revision process beats using the stale status directly at 6h/24h.
