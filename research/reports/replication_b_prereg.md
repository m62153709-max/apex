# Replication Agent B pre-registration (written 2026-12-14, before any replication metric was computed)
Seen before writing: the published papers only (and the welo 0.1.6 CRAN source). Phase I tennis/MLB seasons have
been seen by other APEX agents, so "out-of-period" here is not a clean holdout.
split column: 'val' = the paper's own period, 'test' = out-of-period extension. Nothing is tuned on 'test'.
Intervals: paired bootstrap of the mean loss difference, clustered by week (tennis) or game (MLB PA) or
player/team-season (MLB aggregates), seed apex.SEED.

| Exp | Paper | Primary vs baseline | Metric | Min meaningful effect | Test period |
|---|---|---|---|---|---|
| REP-E20 | Brown 2008 (LIT-016) batting, first half -> second half | James-Stein vs naive first-half avg | MSE of second-half AVG | 10% lower MSE | 2015-2019, 2021-2025 |
| REP-E21 | Miller 2006 Pythagorean, used as forecast | Pythagorean(1.82) first half vs first-half win pct | MSE of second-half win pct | 3% lower MSE | 2005-2019, 2021-2025 |
| REP-E22 | Brill et al. TTOP (LIT-019) | continuous-only model (no TTO steps) vs step model, train season s, score s+1 | squared error of PA wOBA | any CI excluding 0 | 2021-2025 |
| REP-E23 | Kovalchik 2016 (LIT-067) | FiveThirtyEight Elo (career) vs rank logistic | log loss | 0.005 | 2015-2019, 2021-2026 |
| REP-E24 | Angelini et al. 2022 weighted Elo (LIT-069) | games-weighted Elo vs standard Elo | log loss | 0.002 | 2021-2026 |
| REP-E25 | Szczecinski 2022 G-Elo, EPL only | G-Elo (MOV) vs ternary Elo-Davidson | log loss (3-outcome) | 0.003 | 2019/20-2025/26 |
Wheatcroft 2019 (LIT-007) is a simulation study; it is reproduced without an experiment record.
