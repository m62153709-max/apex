# Intelligence lab preregistration (written 2026-12-13, before any test metric was computed)

Only validation metrics had been computed when this was written (`python -m labs.intelligence.{nfl,nba} val`).

| Exp | Target | Train | Validation | Test | Baseline | Primary (chosen on val) | Metric | Minimum meaningful effect |
|---|---|---|---|---|---|---|---|---|
| INT-E01 | NFL home win (ties dropped) | 2013-18 | 2019-21 | 2022-24 | elo (Elo diff, rest) | inj_role | log loss | -0.003 |
| INT-E02 | NFL home margin | 2013-18 | 2019-21 | 2022-24 | elo | inj_role | CRPS | -0.05 points |
| INT-E03 | NBA home win | 2018-19..2021-22 | 2022-23, 2023-24 | 2024-25, 2025-26 | elo (Elo diff, back-to-back) | inj_fresh_plus_points | log loss | -0.003 |
| INT-E04 | NBA home margin | same | same | same | elo | inj_fresh_plus_points | CRPS | -0.05 points |

Decision rule: Preliminary if the 95% date-clustered bootstrap CI of (primary - baseline) is entirely below 0;
Rejected if the mean difference is >= 0; otherwise Inconclusive. An effect smaller than the minimum is reported
as not practically meaningful whatever its CI. Models are fit on train for validation, on train+validation for test.

Information cutoffs. NFL: rows with date_modified strictly before kickoff; missing or later stamps excluded and
counted; 2009 (almost all stamps missing) and 2025-26 (no date_modified column) are not used. NBA: last official
report snapshot per game and team at least 30 minutes before tip; games without a submitted report for both teams
are excluded from every model alike.

Elo parameters were tuned by log loss on training seasons only (NBA grid was widened downward before test; the
optimum did not move). Status weights are fixed priors, not fitted. Player role uses only prior games.
Closing market lines (NFL) appear only as a labelled benchmark.
