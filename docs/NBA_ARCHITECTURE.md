# NBA forecasting architecture (research status, 2026-12-16)

Scope: individual-athlete and team forecasting for the NBA. No player-level forecasts appear here. Everything below is **retrospective on seen seasons**
(validation 2023-24, test 2025-27) and **author-status / audit-status only: nothing is Validated**. Only prospective, ledger-resolved evidence can change that.
Experiment ids are in `research/experiments/`; audits in `research/audits/`; Phase IV player work in `labs/basketball/phase4/player/` and `research/reports/bb_player_phase4.md`.

## Pipeline

```
injury report (official PDF / nba_stats report, hourly) ──► [A] participation  P(plays)
roster history, box scores ───────────────────────────────► [B] minutes distribution | plays   (role state, teammate vacated minutes)
team ratings, schedule, rest ─────────────────────────────► [C] team pace / possessions / expected margin (blowout risk)
[B] + [C] + teammate availability ────────────────────────► [D] usage / shot opportunities (attempts)
[D] + opponent allowance + dynamic ability ───────────────► [E] stat distributions (pts, reb, ast, 3PA, 3PM) given minutes
[E] marginals ────────────────────────────────────────────► [F] joint dependence (pts/reb/ast/3PM; PRA)
```

## Blocks

| Block | Code | Experiments / audit status | Validated? | Information needed | Strong simple baseline it must beat | Evidence so far |
|---|---|---|---|---|---|---|
| A participation | `labs/basketball/phase2/models.py` (Phase II xgb, in production nba-v2.1); `phase3/minutes/play.py` (shadow nba-v3.0-pplay-shadow) | BB-E09 (Phase II), BB-E19 (Replicated as feature engineering), BB-E59 (Preliminary, unaudited) | No (seen seasons; shadow only) | own report status at tip-1h; history of availability; teammate vacancy; rest | boosted learner on the same features without EB; logistic with absences | own status +0.143 log loss; role +0.0049; vacancy +0.0028; EB +0.0018 (BB-E59 test, 104k rows) |
| B minutes | `phase3/minutes/minutes.py`, `phase4/player/min_ablate.py` | BB-E15/E16 (Phase II), BB-E20/E21 (Inconclusive, audit: structure no better than Phase II boost at fixed p), BB-E60 (see below) | No | role history, teammate vacated minutes, starter share | ridge B2 (tuned) and Phase II boosted minutes | model class (GBM vs ridge, same information) is worth about 0.094-0.113 CRPS, more than any report source |
| C team pace / margin | `labs/basketball/ratings.py`, Phase III lineup/RAPM | BB-E39..E46 Inconclusive (RAPM/WOWY/lineup synergy no detectable game-level gain) | No | schedule, rest, ratings | tuned Elo/efficiency model (audited) | no evidence that lineup interactions or possession-level structure help beyond team ratings |
| D usage / opportunities | `phase3/perf/core.py` usage-redistribution factor | BB-E29..E33 Inconclusive (decomposition -0.0159 CRPS vs 0.02 minimum) | No | teammate availability, role | EW rate x context factor (NB) | attempts x Beta-Binomial gains are real but below minimum |
| E stat distributions | `phase2/learners.py`, `phase3/perf`, `phase4/player/perf_engine.py` | BB-E10..E14, BB-E29..E33; BB-E61/E62 below | No | per-minute rate history, opponent allowance, pace | tuned EW rate x Poisson context factor | rate models beat simple by <= 0.1-0.5% CRPS; opponent-by-position adjustment hurts; additive QR -1.36% pts / -1.11% 3PM CRPS vs NB baseline (BB-E63, Preliminary), nothing for reb/ast |
| F joint dependence | `phase2/joint.py`, `phase3/perf/copula.py`, `phase4/player/copula4.py` | PRA copula (Phase III, not saved), BB-E64 (see below) | No | marginals + minutes | independence | dependence is real (pts-3PM corr 0.64-0.67) and small in score terms (energy score about 0.5% better than independence) |

## Information-quality ladder (participation log loss, test 2025-27, drop-one from full 0.2035, BB-E59)
1. Own report status (final hour before tip): **+0.1434** [0.138, 0.148]; no-report-information model 0.1525 worse than full.
2. Role history (minutes EWMAs, Kalman state, appearances): +0.0049.
3. Teammate/opponent vacated minutes: +0.0028.
4. Empirical-Bayes hierarchy: +0.0018 (Phase III's 0.002 reproduced; below its 0.005 minimum).
5. Rest/back-to-back: +0.0016.
6. Workload, starter share, opponent, blowout risk: indistinguishable from 0.
Horizon (BB-E65, test, same learner trained per cutoff; difference vs 1h): 3h +0.021, 6h +0.043, 12h +0.078, 24h +0.087, no report +0.151. Report timing is the largest controllable information variable: the value of the report decays by about half before six hours out.
Minutes (BB-E60, test, conditional CRPS, full 3.098): role history +0.125, teammate vacated minutes +0.100, starter share +0.014, rest +0.006, own status +0.001 (n.s.), others ~0. Own status matters for *whether* he plays, teammates' absences matter for *how long*.
Irreducible (validation, BB-E66): Questionable players play 52% of the time, loss 0.602 vs class entropy 0.693 (floor about 0.59); unlisted players carry 86% of total log loss (rotation/load-management uncertainty).

## Honest gaps, in priority order
1. **Prospective data pipeline.** No cleared, authorised source of new-game outcomes (box scores/minutes) after the ESPN pause (research/STRATEGY_PIVOT.md data gate). Without it nothing can be validated. Also archive the hourly injury poll with retrieved_at (live snapshots so far: 16 files and 18 PDFs, 0 resolved games).
2. **Report timing as a model input.** Forecasts must be issued by horizon; the 1h model degrades 0.02-0.09 at 3-24h. Needs horizon-conditioned participation (status transition model) and honest calibration at each horizon.
3. **Minutes given teammates.** The strongest minutes source is teammate vacated minutes; the Phase III conservation structure did not beat boosted trees. Untested: a boosted model with a team-total constraint post-hoc.
4. **Unlisted-player participation** (86% of log loss): rotation, DNP-coach decisions; features are history only.
5. **Possession-level modelling and lineup interactions.** Evidence: BB-E39..E46 found no detectable game-level gain from RAPM/WOWY/lineup synergy; BB-E42 total-with-possessions -0.0135 [-0.037, +0.009] (inconclusive). There is **no** evidence yet that possession-level or lineup-interaction modelling improves player forecasts; no player-level possession data are in cleared sources.
6. Opponent defence by position/role: tested (BB-E62), hurts (+0.04-0.13% CRPS); not a priority.
7. Age/physical covariates: not in the cleared box-score data.

## Six-week plan with sample-size gates (planning numbers from retrospective sd; gates are prospective games)
| Weeks | Work | Gate |
|---|---|---|
| 1 | Close data gate (authorised outcome source) or declare NFL primary on 2027-01-15; archive hourly report with retrieved_at | >= 1 reconciled game day |
| 1-2 | Audit BB-E59/E60/E65; production feature builder for horizon-conditioned participation (extend shadow nba-v3.0-pplay-shadow, T-1h only today) | auditor replicates drop-one table |
| 2-4 | Horizon-conditioned participation + status-transition model; boosted minutes with teammate vacated minutes; compare to Phase II at each horizon | participation: about 60 games detect the retrospective 0.013 gain, 385 games a 0.005 gain (audit power); minutes: 100 games for coverage |
| 3-5 | Calibration monitoring of all NBA player forecasts (80% coverage within +-0.05 needs >= 246 independent game clusters) | 246 games |
| 4-6 | Stat distributions: keep NB baseline; additive QR only if test gain holds; structural pts = pts3 + 3x3PM copula | prospective n >= 400 games before any claim |
| 6 | Re-rank gaps by measured value; decide on possession-level work only if a cleared play-by-play source exists | source cleared |
Claims allowed before gates: calibration and gross-failure detection only (a loss 0.02 worse than baseline is visible at 200-400 events).
