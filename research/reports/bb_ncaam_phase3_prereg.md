# bb_ncaam Phase III pre-registration (written 2026-12-15, before any season >= 2023 metric of any Phase III model)

Only validation (2020-2022) numbers of the challengers were seen. Phase I test numbers (BB-E06/E07, 2023-27) are public in the
repository but were not used for any choice here. Seasons 2023-2027 are previously examined; results are labelled so.

## Splits
Ratings warm-up 2011-12; head/calibration training 2013+ (expanding, refit each season); hyper-parameter selection =
rolling-origin log loss on seasons 2017-2022 (map refit on 2013..s-1); runs for tuning were truncated at 2022.
Test = 2023-2027 (2027 partial, to 2026-12-13), evaluated once from this specification. Population = Phase I (both teams >=15
games previous season). Out-of-era holdout (single look, PROTOCOL_HOLDOUT.md): seasons 2008-2010, warm-up 2005-2007
(files fetched by the validation workstream / this workstream, never modelled); heads and Phase I baselines refit inside
2006-2007+ only; ratings hyper-parameters are the frozen 2017-22 ones (backward-in-time: robustness test, not validation).

## Baselines (both reported against every challenger)
(a) best existing APEX model: Phase I `logit_full` (BB-E06) for win, `ridge_full` Gaussian (BB-E07) for margin; also Phase I `elo_mov`.
(b) strongest simple model built here: `elo_tuned` = MOV Elo with conference carry-over, neutral factor, early-season K boost,
MOV cap/exponent/offset, non-conference K multiplier, 10 parameters, 360 trial evaluations on the same objective as the challenger
(challenger kf: 10 parameters, 240 evaluations; kfp: 9 evaluations (reduced, disadvantage to kfp)), followed by the same head as the challenger.

## Primaries, metrics, minimum effects (primary minus baseline; negative better)
| id | primary | baselines | metric | min effect |
|---|---|---|---|---|
| BB-E49 | elo_tuned_G0 | phase1_elo_mov | log loss | -0.002 |
| BB-E50 | kf_G0 (hierarchical dynamic margin filter, Gaussian head) | elo_tuned_G0 (strong simple), phase1_logit_full (best APEX) | log loss | -0.002 |
| BB-E51 | kf_T1v (Student-t, heteroscedastic head) | phase1_ridge_full | CRPS (pts) | -0.05 |
| BB-E52 | kfp_G0 (possession model) | kf_G0 | log loss | -0.002 |
| BB-E53 | kf_T1v | kf_G0 | log loss, and log loss within predicted favourite >= 0.90 | -0.002 |
| BB-E54 | kfc_G0 (continuity, rho_c=0.5) | kf_G0 | log loss; also games with min team games played <= 10 | -0.002 |
| BB-E55 | kf_G0 vs ablations hfix/noconf/static/noclip/homog | kf_hfix_G0 | log loss | -0.002 |
| BB-E56 | kfp_T1v, kfc_T1v | kf_T1v | CRPS | -0.05 |
| BB-E58 | hybrid_phase1_kf (Phase I features + filter margin) | phase1_logit_full | log loss | -0.002 |
Head choice: G0 for win probability, T1v for margin were the validation winners (log loss 0.53461 / log score 3.85086).
Frozen filter parameters: `tune_kf.json` best (obj 0.52745); Elo best of `tune_elo.json` (0.53353); kfp best of `tune_kfp.json` (0.52769).
Intervals: date-clustered bootstrap (apex.metrics.paired_bootstrap, 4000 draws). Holm over the 7 binary and 2 margin primaries is
reported as a note (family size 9; n_variants_tried 669). A gain below the minimum is Inconclusive.
Secondary descriptive tables (no decisions): calibration of the favourite by predicted bin (0.5-0.6 ... >=0.98), by conference vs
non-conference, by min games played (<=5, 6-10, >10), neutral vs home, season 2027 partial.
Out-of-era holdout BB-E57: primary kf_G0 vs phase1 logit_full (refit in-window) and elo_tuned_G0, log loss, one look.
Sample-size note for prospective use: sd of per-game log-loss differences is measured in the report; a 0.002 effect needs thousands of games.
