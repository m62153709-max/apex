# MATH Phase III pre-registration (written 2026-12-15 BEFORE any test-split metric of E26..E41 was computed)

Data cutoff 2026-12-15. All test seasons below were examined in Phase I/II by other labs, so every retrospective result
is labelled "previously examined seasons". Selection uses train/validation only. Test is evaluated once with a frozen
specification. `n_variants_tried` counts every configuration whose validation or test score was looked at.

## Splits (match the existing labs so existing APEX models can be compared on identical rows)
| Sport | warm-up (filter only) | train (estimation) | validation | test |
|---|---|---|---|---|
| NBA team margin | <=2005 | 2006-2018 | 2019-2022 | 2023-2027 (partial) |
| NFL team margin | <=2002 | 2003-2017 | 2018-2021 | 2022-2026 |
| MLB run margin | <=2004 | 2005-2021 | 2022-2023 | 2024-2026 |
| ATP / WTA win | <=2004 | 2005-2020 | 2021-2023 | 2024-2026 |
Parameters of every model are fitted on train and evaluated on validation (rolling-origin check); the SAME procedure is
then refitted on train+validation and evaluated on test once. No test season enters any fit or selection.

## E26-E30 dynamic vs static strength (same estimation framework in all sports)
Frozen primary: `kf_dyn` = diagonal assumed-density Kalman rating filter, random-walk drift variance q per game played,
offseason shrink rho and added variance tau, prior variance p0, observation variance r (Gaussian margin) or logistic link,
home advantage hfa; ALL six hyperparameters estimated by maximising the one-step predictive likelihood (type-II ML).
Baselines: (a) `elo`: Elo with K, season carry rho, hfa, new-entrant boost c, predictive sd s, tuned on the same
window by the same optimiser on the same log-likelihood; (b) `elo_crps` (margin sports): the same Elo tuned on CRPS;
(c) `kf_seasonal`: the same filter with q=0 (static within season, hierarchical pooling across seasons by rho/tau/p0);
(d) the existing APEX model (NBA: MATH-E19 `kalman` and `elo_linear`). Primary contrast: kf_dyn minus `elo` (the stronger
of elo / elo_crps on validation is also reported). Metric: Gaussian CRPS of the margin (NBA, NFL, MLB) or log loss of the
win probability (ATP, WTA). Minimum effects (absolute, about 0.3% of the baseline score): NBA 0.02, NFL 0.03, MLB 0.007
CRPS; tennis 0.001 log loss. Date-clustered bootstrap, 4000 draws.
E31 (structural fact) compares fitted q per game, q per season, q/r and the stationary-gain window across sports with
Laplace standard errors; descriptive, no hypothesis test beyond z-tests on log(q_season / p0).

## E32-E33 opponent adjustment under unbalanced schedules
E32: simulation, 360 teams, schedules with conference-block imbalance factor 0..1, truth known; metric RMSE of ratings
and CRPS of held-out games; methods raw average, shrunk SRS (iterative), ridge (lambda by CV), hierarchical EM
(lambda estimated). No minimum effect (simulation, descriptive). E33: NCAAM (the most unbalanced schedule), test
2023-2027, ratings re-fitted weekly using only earlier games, prior mean = rho x last-season final rating (rho tuned per
method on validation 2019-2022). Primary: hierarchical EM minus the best of {SRS, ridge-CV} (chosen on validation).
Minimum effect 0.03 CRPS (0.5%).

## E34-E37 quantile regression / GAM as strong baselines
Targets and populations exactly as NFL-E14 (receiving yards), NFL-E13 (rushing yards), NFL-E12 (QB passing yards),
conditional on playing, same walk-forward (all earlier seasons from 2013), same features (`features(stat)` of
labs.football.phase2.players), same nine quantile levels. Challenger `aqr` = additive P-spline quantile regression
(IRLS), hyperparameters (lambda, knots, smooth columns) selected on validation 2018-2021 only (grid listed in
code, edges not hit or flagged). Comparators: existing APEX `blend` (primary of the lab), `qgb` and the lab's `baseline`.
Metric: level-weighted quantile CRPS (apex.metrics). Minimum effect: 1% relative to the `blend` score; "matches" is
defined as the CI lying inside +/-1%. E37 NBA player points (played games, 2015+ features from nba_player_frame,
validation 2023-2024, test 2025-2027): challenger additive QR and a NegBin GAM versus an XGBoost quantile model
tuned on the same validation block (strong simple model; BB-E10 is unconditional so it is not on the same rows).

## E38 copula dependence (NBA points, rebounds, assists)
Margins: negative binomial GLMs with identical features. Dependence: Gaussian copula with correlation fitted on train
(2015-2022 PIT scores) versus independence. Evaluation 2023-2024 val, 2025-2027 test on player-games with played=1:
CRPS of PRA = pts+reb+ast from 4000 joint samples, and energy score of the 3-vector. Primary: copula minus
independent on PRA CRPS; minimum effect 1% relative.

## E39-E40 conformal recalibration (no new information)
Calibration residuals come from the validation split only (static) and from the trailing 5000 earlier events (rolling,
secondary). Every existing quantile-task experiment with val and test rows is recalibrated (E39: 8 NFL player
experiments NFL-E12..E19, BB-E15, others discovered by scan); E40 does the same for Gaussian mu/sigma tasks via a
scale factor and a mean shift. Primary: pooled relative CRPS change over all quantile experiments (E39) and over all
Gaussian experiments (E40), cluster = date; minimum effect 0.5% relative CRPS. Secondary: coverage error at 50/80/95.

## E41 parameter-uncertainty propagation
For each dynamic filter of E26-E30: Laplace posterior over the six unconstrained hyperparameters (numerical Hessian of
the negative log marginal likelihood at the train+val optimum, flat prior), 24 draws, predictive mixture (Gaussian
mixture CRPS closed form; tennis: mean of probabilities) versus plug-in. Primary per sport difference mixture minus
plug-in; minimum effect 0.2% relative CRPS / 0.0005 log loss; pooled across sports for the reported family test.

## Multiplicity
Holm over the primaries E26, E27, E28, E29, E30, E33, E34, E35, E36, E37, E38, E39, E40, E41 (14), bootstrap p-values.
