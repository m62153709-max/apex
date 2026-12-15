# NFL team (Phase III) pre-registration, written 2026-12-15 before any test-season (2022-2026) or 2003-2005 metric was computed

Splits: filter burn-in 1999-2005 (scores only, parameters not fitted on them); hyperparameter fit (type-II ML for the state space; random
search + coordinate descent for Elo; ML for the compound-score model) on 2006-2017; structure selection on validation 2018-2021; ONE test run on
2022-2026 (2026 through week 14) with parameters frozen at their <=2017 values (no refit on 2018-21, equal for challenger and baselines);
one out-of-era look at never-used 2003-2005 (1999-2002 burn-in; frozen spec, QB-less Elo baseline because pbp QB logs pre-2006 are not loaded).
Market lines/odds are dropped at load and never used. All seasons 2022-26 were seen in Phase I/II: results are "previously examined seasons".

Validation facts already seen when this was written (selection data): Gaussian state space win log loss noqb 0.6383, full 0.6291; discrete
compound model fitted by ML collapsed to Poisson counts with no shared factor and scored worse than Gaussian in margin CRPS (7.554 vs 7.435).
EPA-augmented variant was fitted (train likelihood +0.009k nats vs full) but not scored on validation before this file.

Models: ssm_full (offence/defence/QB Kalman state space, oracle starter), ssm_epa (+EPA observations), ssm_noqb, ssm_disc (compound score),
ssm_env (ssm_full + ridge environment stage, penalties picked on validation walk-forward), honest-QB mixture (carry-forward P(starter)).
Baselines: elo_wide (QB-aware Elo, wide grid, tuned on 2008-2017 win log loss, ~330+ evaluations, edge parameters reported), Phase II qbelo_tuned
(NFL-E10), Phase I elo_qb (NFL-E04, nfl-gamemodel-v1.0 family), logit_full (E02), ridge_margin/ridge_total (E05/E06).

Primaries (Holm, m=4; clusters = season-week; 4000 bootstrap): 
P1 win log loss ssm_full minus elo_wide, min effect -0.004. P2 margin CRPS ssm_full (discretised Gaussian mixture) minus E05 ridge_margin, min -0.10.
P3 exact margin log score ssm_disc minus ssm_full, min -0.02. P4 total CRPS ssm_env minus ssm_full, min -0.05.
Secondary (no claims): ssm_epa vs ssm_full, honest-QB mixture vs same-information Elo, noqb ablation, 2003-2005 look, calibration/PIT sim check.
Gain below the minimum is Inconclusive. n_variants_tried is recorded in each experiment. MDE (80% power, alpha .05) = 2.8 x bootstrap SE.
Dropped for compute: separate offence/defence dynamics variant, personnel/OL interactions (NFL-E38 not run), season Monte Carlo (only game-level PIT).
