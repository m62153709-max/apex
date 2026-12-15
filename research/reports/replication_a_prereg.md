# Replication A: pre-registration (written 2026-12-14, before any test metric was computed)

Seasons are ESPN/nflverse labels (NBA season 2025 = 2024-25). NBA test seasons 2023-2026 and recent NFL seasons
were already seen by Phase I labs, so none of the retrospective tests below is clean.

## Common baseline for schedule/physiology increments (REP-E01, E02, E04)
`m0` = walk-forward decay-weighted ridge margin model (team ratings + home term, refit on every game date from
games strictly before it). tau, previous-season weight and ridge penalty are chosen on validation MSE.
Schedule terms are added in a second stage: OLS of (margin - m0) on an intercept plus the schedule features,
fitted on all seasons before the scored season. The baseline gets the same intercept. Sigma = sd of prior-season
residuals. Regular season only.

| id | claim tested | primary vs baseline | val | test | minimum meaningful effect (MSE, pts^2) |
|---|---|---|---|---|---|
| REP-E01 | NBA rest improves margin forecasts (LIT-027) | +rest (Entine 0/1/2 days dummies, home minus away) vs m0 | 2019-2022 | 2023-2026 | 0.3 |
| REP-E02 | NBA jet lag adds beyond rest (LIT-A01) | +rest+home/away east/west jet lag vs +rest | 2019-2022 | 2023-2026 | 0.3 |
| REP-E04 | NFL rest categories add (LIT-A02) | +MNF/mini/bye vs m0 | 2012-2019 | 2020-2025 | 0.3 |

## REP-E03 (LIT-055, Manner)
Forecast the second half (by game count) of each regular season, fitting within that season only (expanding
window, per game date). Models: ols (paper benchmark, baseline), het (team variances), dyn (AR(1) strengths,
primary), decay (tuned m0, a strong outside comparator). val = 2007-2014 (the paper's seasons), test = 2015-2026.
Claim under test: heteroscedasticity and time variation do not materially improve on OLS. Meaningful = 0.5 MSE.

## REP-E05 (LIT-052, market calibration)
The paper takes de-vigged moneylines as true probabilities. NFL regular season; benchmark-only use of closing
prices. Models: homerate (baseline: prior-seasons home win rate), market (primary), market_recal (logistic
recalibration fitted on prior seasons). val = 2008-2015, test = 2016-2025. Metric: log loss; market_recal minus
market > 0.003 improvement would count against calibration.

## REP-E06 (LIT-033, hot hand, NBA free throws)
Target: each free throw. Baseline: player make probability shrunk to the prior-season league rate, using earlier
dates only, plus within-trip attempt-position effects (1st/2nd/3rd) from prior seasons; shrinkage strength and
career-history weight tuned on validation. Primary: baseline logit + outcomes of the player's previous 1 and
3 attempts in the same season (logistic, fitted on prior seasons). val = 2019-2022, test = 2023-2026.
Metric: log loss. Meaningful = 0.001.

## REP-E07 (LIT-008, beta-transformed linear pool)
NBA home win. Sources: margin-Elo probability and the decay-ridge probability (tuned on 2019-2022). Combiners
fitted on all earlier scored seasons: elp, olp, blp (alpha=beta>=1, as in the paper), blp2 (free alpha, beta).
Baseline: the better single source by validation log loss. Primary: blp. val = 2019-2022, test = 2023-2026.
Metric: log loss. Meaningful = 0.002.

All run once. Uncertainty: paired bootstrap over game dates (apex.scoring plus own check).
