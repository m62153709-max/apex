# bb_player Phase IV pre-registration (written before any test-period metric; supplements PROTOCOL_PHASE4.md)

Written 2026-12-16 (UTC), after validation-only runs for every family and before the frozen test runs. Validation = seasons 2023-24
(walk-forward, train 2019..s-1 for participation/minutes, 2017..s-1 for rate models). Test = 2025-27. NO untouched player-level
data exist (`research/reports/holdout_inventory.md`: pre-2015 player box scores and injury reports do not exist in any permitted
source; the older holdouts are team-level only), so every number below is on **seen** seasons: test seasons 2025-27 were already scored by
Phase II/III and **nothing here can be called Validated**. The ONE frozen test evaluation per family is the discipline we can enforce.
Source files frozen with `apex.freeze` (hashes in `labs/basketball/phase4/player/FROZEN_HASHES.json`, written before the test run).

## Families, primaries, minimum effects (Holm within family, m shown)
| ID | Family | Primary (negative = challenger better for loss; for drop tests positive = group helps) | Baseline | Min effect | m |
|---|---|---|---|---|---|
| BB-E59 | participation information ablation | drop-one-group minus full, log loss, groups STATUS, EB, VAC, REST, WORK, ROLE, START, OPP, SCRIPT (+ STATUS+EB jointly) | `full` boosted (same learner, each set tuned on 4 configs on validation) | 0.001 | 10 |
| BB-E60 | minutes information ablation | drop-one-group minus full, conditional quantile CRPS (gbm), plus ridge vs gbm contrast | `full` | 0.02 | 9 |
| BB-E61 | baseline repair, extended decay grid for all rate stats (3PA primary) | extended grid minus Phase II grid, NB CRPS conditional on minutes | same engine, Phase II grid | 0.003 | 5 |
| BB-E62 | opponent-adjusted rates (MATH-E32/33 NBA version) | adjusted-history and by-position/role context variants minus unadjusted (frozen list in `frozen_perf.json`) | `base_new` | 0.5% of CRPS (relative) | 15 (3 variants x 5 stats) |
| BB-E63 | additive quantile regression / GAM (MATH-E37) | additive QR (lambda frozen on val), NB-GAM, boosted QR minus strong simple baseline, quantile CRPS, pts/reb/ast/3PM | NB simple baseline (E61 engine); Phase II boosted rates also shown | 1% relative | 4 stats x 2 |
| BB-E64 | multivariate dependence given minutes (E38) | Gaussian/t/empirical copula and structural pts=pts3+3x3PM variants minus independence; scaled energy score, PRA CRPS, PRA log score | independence; Gaussian copula as the Phase III reference | 0.5% relative ES; 0.03 PRA CRPS | 3 |
| BB-E65 | forecast horizon, participation | log loss by cutoff 1,3,6,12,24,36 h (same learner trained per horizon) | h=1 | descriptive (differences 0.002 judged) | - |
| BB-E66 | irreducible participation error | descriptive only, validation seasons: per class loss, class entropy, learning-curve floor | - | - | - |

Equal tuning: every information set (participation) and every (set, model class) (minutes) chooses among the same 4 boosted configs
(A-D) / 3 ridge penalties on validation; the chosen config is frozen per set (`frozen_part.json`, `frozen_min.json`). n_variants_tried is
counted below. Phase III selections and the Phase III test numbers were known to the author; they did not enter any selection here.

## Information groups (columns)
STATUS = Out/Doubtful/Questionable/Probable/Available one-hot + team report submitted. EB = chronological empirical-Bayes rates of the
player in his status class, listed-any, back-to-back and team-Questionable rates and previous-game flags. VAC = teammate/opponent vacated
minutes (status-derived; note a player's own status does not enter his VAC, but teammates' statuses do, so drop_STATUS leaves report
information in VAC; `noreport` removes STATUS+EB+VAC). REST = rest days, opponent rest, back-to-back, days since last appearance,
team games played. WORK = minutes last 3/7 days, games last 7 days, games missed. ROLE = minutes EWMAs, Kalman role state, season/career
appearances (career appearances in the dataset is the only age proxy: birth dates are not in the box scores and are not fetched here),
starter-share state is in START. OPP = opponent pace and allowed per-possession totals. SCRIPT = blowout risk: |expected margin|, expected
points and pace. CTX (always) = home, playoff, position.

## Honest limitations stated in advance
All test seasons are seen; Holm and cluster bootstrap by game date (2,000 resamples); the minutes distribution layer uses residual
quantiles from a time-ordered holdout season; participation OOF for the unconditional minutes CRPS is the frozen Phase III BB-E19 model
(same for every minutes set, so the unconditional comparison isolates minutes information); the horizon study uses retrospective hourly
injury reports (2022+, about 22 per game; 2019-21 about 6 per game), never the 2026-12 live snapshots (see report section 6).

## Validation outcomes that fixed the specifications (2023-24 only; n_variants_tried counted here)
- Participation: 22 information sets x 4 boosted configs x 2 seasons = 176 fits; chosen config per set in `frozen_part.json` (mostly D = 900 trees, depth 7, lr 0.02).
- Minutes: 19 sets x (4 gbm configs + 3 ridge penalties) x 2 seasons = 266 fits; chosen per (set, class) in `frozen_min.json`.
- Rate engine: 14 variants x 5 stats x 2 seasons = 140 fits (3PA regrid: the extended decay grid 0.7..0.995 selects the same decay 0.9 and shrinkage 5 as the Phase II grid,
  so BB-E61 is expected to be an exact tie; it is run on the test seasons anyway because tuning is refit per fold). Frozen test variants (`frozen_perf.json`):
  base_old, base_new, adjT1, adjT05, adjP1500, adjPR1500, ctxPR1500, ctxTP300; primaries adjT1 (history adjusted by team allowance), adjPR1500 (history adjusted
  by position x role allowance, kappa 1500 minutes) and ctxPR1500 (current-game position x role allowance), each versus base_new, 5 stats, Holm m = 15.
- Horizon: cutoffs 1,3,6,12,24,36 h; the 36 h cutoff has zero submitted reports in every season (no report information exists that early), i.e. it is the no-report case.
- Irreducible error (BB-E66): validation only, `part_floor.py`.
- GAM/QR and copula validation: results appended to this file before their test runs (second addendum below).

## Correction before any test metric (2026-12-16)
Validation exposed two information leaks in my first group definitions, both fixed BEFORE any test run (all earlier validation files deleted and rerun):
(i) `rank` (own minutes rank under the status-based availability prior) and `team_qmin` (team sum incl. the player's own status-based expected minutes) carried the
player's own report status through the "START"/"VAC" groups, so `drop_STATUS` and `noreport` still contained the status (first-pass drop_STATUS cost only 0.003 log loss instead of 0.123).
(ii) `eb_c` (EB rate of the player's own status class) is indexed by his status. Final definitions: STATUS = st1-5, submitted, rank; EBC = eb_c; EB = status-free hierarchical history rates;
VAC = teammate/opponent vacated minutes incl. `team_qmin_oth` (= team_qmin - own em1*q_prior); `drop_STATUS` removes STATUS+EBC, `drop_EB` removes EB+EBC, `noreport` removes STATUS+EBC+VAC.
Config grids were reduced to two boosted configs per set (participation C/D, minutes gbm C/D, ridge penalties 3/30) for the rerun; counts above should be read as 22 sets x 2 configs x 2 seasons
= 88 fits (participation), 18 sets x (2 gbm + 2 ridge) x 2 seasons = 144 fits (minutes) in the FINAL validation, after ~400 fits in the discarded first and second passes.

## Second addendum (validation of BB-E63/E64, before their test runs)
Validation (2023-24, quantile CRPS relative to the NB simple baseline): additive QR lam=30 pts -1.35%, reb +0.03%, ast -0.10%, 3PM -1.39%; NB-GAM -0.64/-0.01/-0.14/-0.38%; boosted QR +0.25/+1.7/+1.2/-1.6%; linear QR worse. Frozen: lam 30, GAM alpha 3 (`frozen_gamqr.json`); primary aqr, minimum 1% relative (met on validation for pts and 3PM only).
Copula validation: scaled energy score indep 0.8072/0.8023 vs Gaussian 0.8030/0.7984, t8 0.8025/0.7982, empirical 0.8027/0.7981, structural Gaussian 0.8020/0.7974 (2023/2024); PRA CRPS differences <= 0.008 (minimum 0.03: will be Inconclusive). Frozen variants in `frozen_copula.json`. Second freeze hash recorded in `FROZEN_HASHES_2.json`.
Post-freeze bugfix (2026-12-16): gamqr.p2_nb now drops duplicate (game, athlete) keys of the Phase II reference before the merge (crash on 2025 pts duplicates); no effect on primaries or frozen config; hash in FROZEN_HASHES_2.json refers to the pre-fix file.
