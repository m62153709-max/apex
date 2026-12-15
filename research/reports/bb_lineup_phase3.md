# bb_lineup Phase III: stint-based RAPM and roster strength (BB-E39..E46)
Pre-registration: `research/reports/bb_lineup_phase3_prereg.md`. Hypotheses: `research/hypotheses/phase3_bb_lineup.json`. Code: `labs/basketball/phase3/lineup/`. State: `STATE.md` there. Cached tables: `data/processed/basketball_p3/`.
All numbers are from this lab's own runs (`final_results.json`, `subset_results.json`, `total_results.json`, saved experiments); unaudited. Test seasons 2025-2027 were already examined in Phase I/II, so all results are retrospective.

## Bottom line
Stint-based RAPM is better than the Phase II WOWY on validation and on stint-level holdout, but on the test block it does NOT beat the tuned Phase II roster-aware model (BB-E17/E18) and adds nothing detectable beyond it. Every primary is Inconclusive. Roster-aware strength of any kind still beats the simple injury adjustment (about -0.0066 log loss, -0.082 CRPS) and the no-roster baseline. Lineup synergies: not supported. Aging drift and injury-return inflation: not supported. The honest conclusion is that WOWY (minutes-share ridge with a box-score prior, already in Phase II) already captures what stint data can add at game-forecast resolution. No prospective proposal is warranted.

## Data question (settled)
Lawful source: sportsdataverse `espn_nba_pbp` (ESPN-derived play by play, CC-BY-4.0), already in `data/raw/nba/espn_nba_pbp` through `apex.data.fetch` with manifest lines; the 2027 file was fetched once under the same release (no scraping, no stats.nba.com). Stints rebuilt from box-score starters plus substitution events (`stints.py`), validated against box minutes: 2021-2027 about 98-99% of games have every player within 2 minutes (3 for the filter); 2018-2020 only about 70-75% usable; 2016-2017 unusable (substitution log incomplete, mean minute error 8.5), excluded. Final table: 580,287 stint-side observations, 10,797 games (2018-2027), 1,456 players. ESPN plus-minus matches reconstructed plus-minus within about 0.8 points per player-game (median), a residual from ordering of substitutions around free throws. Possessions are estimated by FGA + 0.44 FTA - ORB + TOV per stint, so possession counts are approximate. Team lineups are not confirmed starters; expected minutes come from Phase II (p_play x mhat) at the 1h cutoff (bb_minutes outputs not used).

## Models (likelihood, priors, estimation)
Observation, one per stint and offence side: y_k = 100 * points_k / poss_k, weight w_k = poss_k,
y_k | theta ~ N( mu + h * s_k + sum_{i in off_k} o_i + sum_{j in def_k} d_j , sigma^2 / w_k ), sigma^2 = 14,308 (pooled), s_k = +1 home offence, -1 away. d_j > 0 means the defender allows more; features use -d.
- M1 ridge RAPM: o_i, d_j ~ N(0, tau^2), tau^2 = sigma^2/lambda; posterior mean = (G + lambda I) theta = b with exponentially decayed Gram sums G = sum_t 2^{-age/hl} X_t' W X_t, refit monthly on strictly earlier stints. Selected on the stint holdout (2021-10..2024-07): lambda 3000, half-life 24 months (grid edge checked by extending to 1000/1800; optimum interior).
- M2 box-prior (hierarchical) RAPM: theta_i ~ N(z_i' gamma, tau_g(i)^2), z_i = shrunk per-36 box rates (pts, FGA, FTA, 3PM, ORB, DRB, AST, STL, BLK, TOV, PF), position group, experience (years since first box-score season, an age proxy), gamma by minutes-weighted ridge regression of the stage-1 estimates (one empirical-Bayes EM step, offence and defence separately), group precision multipliers clipped to [0.5, 2]. lambda2 = 3000 (grid 1000..30000).
- M3 dynamic: mean-field Kalman filter, theta_{i,t} = theta_{i,t-1} + drift(exp) + eta, eta ~ N(0, q_month [+ q_season at season turn] [+ kappa q_month returning players]); sequential Gaussian update with diagonal posterior covariance (one Cholesky of the active block per month). Selected tau0 1.8, q_month 0.03, q_season 0.05; drift and kappa selected 0 (grid -0.5/0.5 and 2/8 were worse).
- Roster strength for a game: sum over players of (p_play x expected minutes share) x rating (net = off - d), plus the change relative to the recent rotation, home minus away, entered next to the BB-E01 features and inj_diff in the same logistic (win) / ridge-plus-Gaussian (margin) walk-forward as BB-E17/E18.
- M4 possession model (BB-E42): total = BB-E03 ridge features + injury-aware box roster sums + pace x [(off_h - def_a) + (off_a - def_h)]/100.
- M5 interaction (BB-E46): offence term 0.5(||sum_{i in lineup} v_i||^2 - sum ||v_i||^2), v_i in R^r, ridge mu, L-BFGS on main-effect residuals.
Cost: monthly refit about 0.5-1 s; full path of 84 months about 1-2 min on one core. Identifiability: ridge makes it unique; teammates who never play apart are only separated by the prior (the main failure mode: collinearity, hence shrinkage toward the box prior). Predictive distributions are Gaussian margin with residual sigma, as in Phase II; conditional on the Phase II minutes model (unconditional on participation via p_play weights).

## Stint-level holdout (hyper-parameter selection; weighted MSE, null = intercept + home only 3976.10)
ridge no decay 3948.3 (lam 3000); ridge hl 24 3947.60 (0.71% gain); box-prior 3945.55 (0.77%); Kalman 3946.06 (0.75%); Kalman with box-prior entry 3946.08. Signal at stint level is a fraction of one percent of variance, as is typical for RAPM.

## Game-level validation (2022-2024; selection data) and test
Validation: win log loss WOWY E17 0.61638, best of 8 tuned WOWY variants 0.6163 (60/730/18), ridge RAPM 0.6147, Kalman 0.6149, box-prior RAPM 0.6135 (primary). Margin CRPS WOWY E18 7.5561, best tuned WOWY 7.5532 (20/365/18), box-prior RAPM 7.5323 (primary). My reproduction of the E17/E18 validation numbers is exact.

Test, previously examined seasons (primary minus comparator, negative better, date-clustered 95% CI; 3013 games):
| id | target | comparator | delta [CI] | min effect | status |
|---|---|---|---|---|---|
| BB-E40 | win log loss | best tuned WOWY | +0.00194 [-0.00160, +0.00538] | 0.003 | Inconclusive |
| BB-E40 | | Phase II E17 primary | +0.00199 [-0.00172, +0.00558] | | |
| BB-E40 | | injury adjustment | -0.00656 [-0.01193, -0.00156] | | |
| BB-E40 | | no roster | -0.00974 [-0.01588, -0.00387] | | |
| BB-E41 | margin CRPS | best tuned WOWY | +0.02873 [-0.00446, +0.06098] | 0.03 | Inconclusive |
| BB-E41 | | Phase II E18 primary | +0.02197 [-0.00948, +0.05239] | | |
| BB-E41 | | injury adjustment | -0.08248 [-0.13146, -0.03687] | | |
| BB-E41 | | no roster | -0.13549 [-0.19243, -0.07861] | | |
| BB-E39 | margin CRPS, actual minutes | best tuned WOWY (primary: box-prior RAPM + WOWY) | -0.00025 [-0.02030, +0.01873] | 0.03 | Inconclusive |
| BB-E42 | total CRPS | injury-aware ridge | -0.01348 [-0.03509, +0.00903] | 0.03 | Inconclusive |
| BB-E42 | | BB-E03 ridge | -0.10354 [-0.15292, -0.05021] | | |
| BB-E46 | stint weighted MSE | main-effects RAPM | +1.479 [+0.734, +2.229] (worse) | | Inconclusive (data do not support synergy; author could mark Rejected) |
Absolute test losses (win log loss / margin CRPS): no roster 0.60539 / 8.02098; injury adjustment 0.60221 / 7.96798; WOWY E17/E18 0.59366 / 7.86353; ridge RAPM 0.59673 / 7.89965; Kalman 0.59724 / 7.89944; box-prior RAPM 0.59565 / 7.88549.
Holm over the three primaries (E40, E41, E42): none is significant in the favourable direction, so the correction does not change anything.

## Ablations (test, same bootstrap)
- Box prior vs plain ridge RAPM: win -0.00107 [-0.00216, -0.00003]; margin CRPS -0.01416 [-0.02457, -0.00415]. The hierarchical prior helps and is the component that moves RAPM toward WOWY, but not past it.
- Dynamic: Kalman minus EW ridge: win +0.00052 [-0.0011, +0.0023]; margin -0.0002 [-0.016, +0.015]. No-decay ridge minus EW ridge: win +0.0001, margin +0.0072 [-0.003, +0.018]. Aging drift and injury-return inflation were not supported at stint level (selected 0), so "Kalman" equals "Kalman plain". Box-prior entry for new players: -0.0003 [-0.0016, +0.0010]. Separate off/def vs net: +0.0001 [-0.004, +0.004] (no extra information).
- Without inj_diff the RAPM model loses 0.0003 log loss on validation: the minutes-weighted strength already carries most of the injury information (p_play).
- Roster-change subsets: the pre-defined "top-8 rotation player has p_play < 0.3" flag is true for 2334 of 3013 test games, so it does not isolate roster-change games (a flawed definition; not further tuned); results there mirror the overall ones (RAPM vs WOWY +0.0022 log loss, +0.032 CRPS, both CI covering 0). The new-team-player flag was empty and is unreported. Roster-change reasoning therefore remains untested at fine resolution.
- Interactions: validation gain at most 0.38 of 3927.7 weighted MSE (0.01%) at the weakest shrinkage, none at stronger; test worse by +1.48 [+0.73, +2.23]. No support for pairwise synergy at this sample size.

## Negatives and limitations
- Test results are previously examined seasons; n_variants_tried is recorded (game level 21 specs per task, plus about 40 stint-level hyper-parameter configurations). Baselines tuned as hard as challengers (8 WOWY variants); the best tuned WOWY is not materially better than E17.
- Stint data cover only 2018+ (about 72% of 2018-2020 games), so 2019-2020 ratings are thin; the larger WOWY history from box scores (2015+) is an advantage for the baseline.
- Possession counts are approximated; substitution ordering errors affect stints slightly.
- RAPM is not causal; mean-field Kalman ignores teammate covariance; the injury-return and aging effects use proxies (gap since last game; experience years), no actual age or injury-type data.
- Minutes models are Phase II's, not bb_minutes; h = 1h cutoff only.
- Saved experiment predictions: the apex.experiment prediction store (BB-E39, E40, E41, E42, E46). E43-E45 (dynamic, hierarchy ablations, subsets) are reported as ablation numbers above (in E41 meta) rather than separate prediction files.

## Prospective proposal
None. The challenger does not clear the pre-registered minimum against the tuned baseline; nothing is entering `prospective.py`. A fresh holdout (the prospective ledger) or earlier seasons with full lineup data (2013-2017 after repairing substitution logs) would be needed to detect a gain below about 0.003 log loss.

## Reproduce
`OMP_NUM_THREADS=1 uv run python -m labs.basketball.phase3.lineup.<stints|obs|boxfeat|tune|tune2|freeze|base_cache|exp_team3|exp_team3 oracle|finalize|exp_total|interact val|interact|subsets>` (stints takes seasons as arguments; stage order as listed).
