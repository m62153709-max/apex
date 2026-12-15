# Basketball preregistration (written 2026-12-14T04:06Z, before any test-season metric was computed)

## Splits (season = ESPN end year)
| Sport | Rating warm-up | Train | Validation | Test |
|---|---|---|---|---|
| NBA (E01-E05) | 2004-2005 | 2006-2018 | 2019-2022 | 2023-2027 (2027 partial, to 2026-12-13) |
| NBA injury (E08) | 2004-2019 | 2020-2021 | 2022 | 2023-2027 |
| NCAAM (E06-E07) | 2011-2012 | 2013-2019 | 2020-2022 | 2023-2027 (2027 partial) |

Learned models are refitted for each evaluation season on all earlier seasons from the first training season
(expanding window). Rating-system hyperparameters were tuned on validation seasons only
(labs/basketball/tune.py). The NCAAM grid was widened once after the first validation pass.

## Population
NBA: all regular-season, play-in and playoff games between the 30 franchises. NCAAM: games where both teams
played >=15 games the previous season (Division I proxy). Players: player-games with minutes>0 and >=5 prior
appearances (CONDITIONAL on appearing; not knowable pre-game).

## Experiments, baseline, primary, metric, minimum meaningful effect (primary minus baseline)
| ID | Baseline | Primary | Metric | Min effect |
|---|---|---|---|---|
| BB-E01 NBA win | elo_mov (native Elo formula) | logit_full | log loss | -0.002 |
| BB-E02 NBA margin | elo_linear | ridge_full | CRPS (pts) | -0.05 |
| BB-E03 NBA total | team_rolling10 | ridge_full | CRPS (pts) | -0.10 |
| BB-E04 NBA player points | season_avg | gbm_full | CRPS (pts) | -0.05 |
| BB-E05 NBA player minutes | roll10 | gbm_full | CRPS (min) | -0.10 |
| BB-E06 NCAAM win | elo_mov (logistic-calibrated Elo) | logit_full | log loss | -0.002 |
| BB-E07 NCAAM margin | elo_linear | ridge_full | CRPS (pts) | -0.05 |
| BB-E08 NBA win + injury report | logit_full (2020+ train) | logit_full_plus_injury | log loss | -0.003 |

Baselines and primaries were chosen from validation results (the stronger simple baseline in each case; raw
NBA Elo beat a re-fitted logistic map, the reverse for NCAAM). A validation check of training-window length
(6/9/12/all seasons) showed differences below 0.001 log loss, so the expanding window is kept.

ORACLE_upper_bound_not_a_forecast uses who actually played tonight. It is reported only as an information-value
bound and is never a forecast.

## Hypotheses
BB-H01..H16 as coded in labs/basketball/hypotheses.py (direction, minimum effect and decision rule are in that
file, frozen with this document). Status is judged on test seasons: Preliminary if the 95% CI excludes zero in
the predicted direction and the estimate >= minimum effect; Rejected if the CI upper bound is below the minimum
effect; else Inconclusive. H06 and H08 use whole-history descriptive comparisons (2004-2013 vs 2023-2027; early
differential shrinkage) which do not involve model selection.

## Prior exposure
Coverage checks showed game counts for all seasons; no test-season model metric was computed before this file.

SHA-256 of labs/basketball/hypotheses.py at preregistration: 2b54b034548134316ffe813f4c926002f218417e3887c1ee0ed9df44af01e84f

## Amendments made AFTER test results were seen
1. common.signals gained an evaluation cutoff (results of games tipping after 2026-12-14T01:00Z are ignored) so
   reruns are unaffected by later data refreshes. BB-E01..E03 predictions were regenerated and matched exactly.
2. Interpretive caveats were appended to the BB-H09, BB-H11 and BB-H12 finding text (hypotheses.py therefore no
   longer matches the hash above). No test, threshold, status rule or status changed.
3. Weakness text of BB-E01 and BB-E08 extended. No model, feature, split or metric changed.
4. A diagnostic of injury-report timestamps was run (date-only rows); no refit.
