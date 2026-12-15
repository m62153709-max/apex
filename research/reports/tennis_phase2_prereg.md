# Tennis Phase II pre-registration (written after validation, before any Phase II test metric)

**Data and splits.** Same TennisMyLife files as Phase I. Warm-up 2000-2004, train 2005-2020, validation 2021-2023,
test 2024 to 2026-11. Test fits use 2005-2023. **The test block has been seen** (Phase I labs and the audit);
there is no fresh holdout. Phase I results (Markov totals failure, MATH-E22/E23) motivated the design.

**Tuned on validation** (values in `data/processed/tennis/phase2_config.json`): margin-Elo K, margin weight, idle
regression, surface K multiplier; state-space variances, drift, match noise, court variance, newcomer offset;
quadrature variance scales; logistic C; Elo-conditional totals bins and shrinkage; blend weight.

**Primary comparisons** (delta = primary minus baseline, date-clustered bootstrap 95% CI; Preliminary only if the
CI is below zero and the gain reaches the minimum effect; Rejected if the CI excludes a gain of that size):

| ID | Tour | Baseline | Primary | Metric | Min effect |
|---|---|---|---|---|--:|
| TEN-E11 / E12 | ATP / WTA | logit_strong (Phase I features + margin Elo) | logit_ss | log loss | 0.002 |
| TEN-E13 / E14 | ATP / WTA | elo_cond (history by surface, best-of, Elo closeness) | ss_anchored | games CRPS | 0.03 |
| TEN-E15 / E16 | ATP / WTA | elo_cond | ss_anchored | deciding-set log loss | 0.003 |

`ss_anchored` had the lowest validation games CRPS on both tours (the chosen blend weight was 1.0, so
`ss_blend` is identical). Secondary, not decision rules: logit_ss and ss_point vs strong_elo; ss_point vs
ss_nounc; ss_unc vs ss_nounc / elo_cond. No multiplicity correction.

**Expectation from validation:** logit_ss improves on logit_strong by only about 0.0003, far below the minimum.

**Simulator export rule** (decided on validation): replace only if state-space posterior means (no court effect)
beat Phase I serve/return point estimates on winner log loss AND games CRPS on both tours. Validation: games CRPS
is better, winner log loss is worse (ATP 0.6237 vs 0.6173, WTA 0.6294 vs 0.6198). **Not replaced.**

**Prospective model** (validation-selected): logit_ss for the winner, ss_anchored for games and deciding set.

## After the test run
No model, hyper-parameter or selection rule was changed. The prospective plugin's eligibility filter (main-tour
events only; recorded, recent rank required) was tightened after a WTA 125 record showed a missing rank being
read as rank 1500 / 0 points. This affects no backtest number.
