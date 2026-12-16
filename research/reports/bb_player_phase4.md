# bb_player Phase IV (NBA individual athlete modelling). Author statuses only; nothing Validated.
Prereg: `research/reports/bb_player_phase4_prereg.md` (includes a correction note). Code: `labs/basketball/phase4/player/`. State/resume: `labs/basketball/phase4/player/STATE.md`.
Data caveat: no untouched player-level seasons exist (holdout inventory: pre-2015 player box scores and injury reports do not exist in permitted sources; older holdouts are team-level only). Validation = 2023-24, test = 2025-27, both SEEN. Frozen spec hash ab7ade9b5363bb88fdcf580135e15e36b739a974bef9a42d9ffec7ed63a3b3ff (participation, minutes, horizon, rate engine).

## Completion status (honest)
| Direction | Experiment | Validation | Frozen test (seen seasons) |
|---|---|---|---|
| 1a participation information ablation | BB-E59 (saved, Preliminary) | done | DONE (66 fits, one evaluation) |
| 1b minutes information ablation | BB-E60 | done | NOT RUN (machine load made fits take 15-50 min each; chain killed; resumable) |
| 1c irreducible error | BB-E66 | done (validation only by design) | n/a |
| 6 horizon | BB-E65 | done | NOT RUN |
| 2 baseline repair (3PA regrid) | BB-E61 | done | NOT RUN |
| 3 opponent-adjusted rates | BB-E62 | done | NOT RUN |
| 4 GAM / additive QR (MATH-E37) | BB-E63 | NOT RUN (code written, untested end to end) | NOT RUN |
| 5 copula / energy score | BB-E64 | partial: 2023 only, descriptive | NOT RUN |
Only BB-E59 is saved as an experiment. Everything marked validation-only is selection-data evidence, not test evidence.

## 1a. Participation: marginal value of each information source (BB-E59, test 2025-27, log loss, 104k rows, date-cluster bootstrap, Holm m=10)
Same boosted learner, each set tuned on the same 2 configs on validation. Full set 0.2035.
| Group removed from full | minus full (positive = group helps) | 95% CI | Holm p |
|---|---|---|---|
| own report status (STATUS+own-class EB rate) | +0.1434 | [0.138, 0.148] | 0.005 |
| role history (minutes EWMAs, Kalman state, appearances) | +0.0049 | [0.0042, 0.0056] | 0.005 |
| teammate/opponent vacated minutes | +0.0028 | [0.0021, 0.0035] | 0.005 |
| EB hierarchical rates | +0.0018 | [0.0014, 0.0023] | 0.005 |
| rest / back-to-back / days since | +0.0016 | [0.0011, 0.0022] | 0.005 |
| workload, starter share, opponent, blowout risk | within +-0.0003 of 0 | include 0 (opponent -0.0003, p 0.20) | >0.19 |
Additions to own history only (base 0.3724): + own status gives -0.161 [0.155, 0.167]; full minus no-report-info 0.1525. Rest and teammate vacancy each add about 0.012-0.015 when no status is available, ~0.003 when it is.
Reading: the model class is not the story. Own final-hour report is ~97% of all recoverable information; every other source is worth a few thousandths. The Phase III EB claim is reproduced at 0.0018 (below its 0.005 minimum). Two grouping leaks (own status leaking via rank, team_qmin and eb_c) were found and fixed before any test number; first-pass drop_STATUS cost 0.003 instead of 0.143.

## 1b. Minutes (validation 2023-24 only, conditional CRPS on playing; test not run)
GBM full 3.186; ridge (B2-like) with the same information 3.281, i.e. model class is worth 0.094 (3%), more than any single source. Removing: role history +0.111, teammate vacated minutes +0.079, starter share +0.016 (all Holm 0.004); own status +0.0002 (nothing once teammates' vacancy is known), rest +0.003, workload -0.001, opponent -0.0035 (helps to drop), blowout +0.001. Add-in: own history 3.348; + vacancy 3.197. So for minutes, who else is out matters, own report status does not once you are playing.

## 1c. Irreducible error given the report (validation, BB-E66)
Share of log loss: unlisted players 86%, Questionable 8%, Available 4%, Out 0.7%. Questionable: loss 0.602 vs class-only entropy 0.693 (everything we know buys 13% of the uncertainty); learning-curve floor ~0.593, so little left to gain. Unlisted (rotation/load management, base play rate 0.78): loss 0.2595, extrapolated floor 0.215 (weak extrapolation; curve still falling). Questionable remains a near coin flip (play rate 0.52).

## 6. Horizon (validation, log loss, same learner trained per cutoff)
1h 0.2198 (submitted 98%), 3h 0.2394, 6h 0.2608, 12h 0.2875, 24h 0.2964 (submitted 75%), 36h 0.350 (no report exists: submitted 0.2%; equals the no-report model). Waiting from 24h to 1h is worth 0.077 log loss. Snapshot archive: 16 live parquet snapshots (2026-12-14 05:00Z to 12-16 03:00Z) and 18 PDFs (2026-12-04..15); a re-download of the same hourly history, 0 of 99,055 earlier rows revised, and 0 snapshot-era games (26 listed) have box-score outcomes. So prospective horizon scoring has n = 0 games today. The horizon test above uses the retrospective hourly report history (about 22 reports per game from 2022, about 6 for 2019-21). Archival hook proposal: store every poll's raw report with retrieved_at and tip, and score participation at fixed offsets T-24, T-12, T-6, T-3, T-1 h once at least 385 games per offset are complete.

## 2. Baseline repair (validation 2023-24)
Extended decay grid (0.7-0.995) selects the same decay 0.9 and shrinkage 5 for 3PA as the Phase II grid, so the 3PA optimum is now interior and the result is unchanged (CRPS 0.84073 both). The Phase III 3PA gap to the structured model is therefore not a grid artefact. Baselines already carry teammate absences (usage redistribution factor; B2 and boosted sets include vacancy). WOWY grid edges not re-tuned: lineup challenger loses even against edge-limited baselines, and widening only strengthens the baseline.

## 3. Opponent adjustment (validation, CRPS vs base_new; negative better; units 0.001)
MATH-E32/E33 are in fact NCAAM team-level registrations; this is the NBA player version, newly registered. Team-allowance-adjusted history (adjT1): ast -0.15, 3PA -0.73, 3PM -0.04, pts -0.44, reb -0.14 (about 0.1% of CRPS, below the 0.5% minimum). Position or position x role adjustment of history or context: +0.0 to +2.1 (worse), noise from thin cells even with shrinkage kappa=1500 minutes. Position/role opponent defence is not supported by the data. Frozen test run not executed.

## 5. Copula (partial, 2023 only, descriptive)
Observed pts-3PM correlation 0.635. Independent-marginal structural form (pts = pts3 + 3x3PM) reproduces it by construction (0.64-0.65); Gaussian/t/empirical copulas on (pts, reb, ast, 3PM) give 0.55-0.58, confirming the 0.59 vs 0.67 Phase III gap is the dependence between points and threes, not copula family. Energy score and PRA CRPS gains not established (Gaussian-copula antithetic-pairing bug found and fixed; those rows are discarded). Not run on test.

## 4. GAM / additive QR: not run (age is not available in the box scores; career appearances would be the proxy).

## n_variants_tried
Participation about 620 fits across three validation passes (final 88), minutes about 550 (final 144), rate engine 140. Test: 66 participation fits, one pass.

## Reproduce
`uv run python -m apex.resources run --name bb_p4 -- uv run python -m labs.basketball.phase4.player.{part_ablate,min_ablate,part_horizon,perf_run,gamqr,copula4} test` (resumable per file); analysis `analyze.py test [min]`, `summ_perf.py`, `save_exps.py`.

## UPDATE (2026-12-16, later): frozen test runs completed
Statuses: BB-E59 Preliminary, BB-E60 Preliminary, BB-E61 Inconclusive (tie), BB-E62 Inconclusive/Rejected direction, BB-E63 Preliminary, BB-E64 Inconclusive, BB-E65 Preliminary. BB-E66 floor is validation-only (no experiment file). All seen seasons, unaudited.
- BB-E60 minutes (test, conditional CRPS, full GBM 3.098; ridge same info 3.212): drop role +0.125, vacated minutes +0.100, starter share +0.014, rest +0.006, own status +0.001 (n.s.), opponent -0.002, workload/blowout ~0.
- BB-E65 horizon (test log loss; diff vs 1h [95% CI]): 1h 0.2035; 3h +0.021 [0.019,0.022]; 6h +0.043; 12h +0.078; 24h +0.087 [0.082,0.092]; no report +0.151 [0.146,0.157].
- BB-E61/E62 (test CRPS vs base_new): extended grid identical to Phase II grid for all 5 stats (tie). adjT1: pts -0.0004 [-0.0007,-0.0001], 3PA -0.0005 [-0.0008,-0.0003] (about -0.01% to -0.06%, far below 0.5%); adjPR1500 and ctxPR1500 worse (+0.03 to +0.13%).
- BB-E63 (test, quantile CRPS vs NB baseline; row-block CI): additive QR pts -1.36% [-1.48,-1.25], 3PM -1.11% [-1.28,-0.95], reb +0.07%, ast -0.15%; NB-GAM pts -0.64%, 3PM -0.34%; boosted QR 3PM -1.33% but reb +1.52%; linear QR worse. Minimum 1% met for pts and 3PM only. Age not available (career appearances only).
- BB-E64 (test): scaled energy score indep 0.8135, Gaussian 0.8093, t8 0.8094, empirical 0.8087, structural pts=pts3+3x3PM 0.8077 (-0.71%); PRA CRPS 3.063 / 3.058 / 3.051 (gain 0.012 < 0.03). Pts-3PM correlation observed 0.663 vs independent 0.368, Gaussian 0.572, empirical 0.595, structural 0.658. Log score of PRA not improved (3.040 vs 3.041).
- Second freeze: FROZEN_HASHES_2.json (gamqr, copula4, frozen_gamqr/copula json); one post-freeze bugfix disclosed in prereg. Architecture: docs/NBA_ARCHITECTURE.md.
