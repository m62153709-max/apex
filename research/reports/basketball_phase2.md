# Basketball Phase II

Pre-registration: `research/reports/basketball_phase2_prereg.md`. Numbers below are recomputed by `apex.scoring`
and are unaudited. Test seasons 2025-2027 were already scored in Phase I, so they are not fresh; only the prospective
ledger is clean. Player scores are unconditional (did-not-play counts as 0) and share one participation model.

## Test results (primary minus baseline; negative is better)
| id | target | n test | loss | baseline | primary | delta [95% CI] | author status |
|---|---|---|---|---|---|---|---|
| BB-E09 | NBA player participation probability (official report + history) | 104072 | log_loss | 0.28860 | 0.21760 | -0.07100 [-0.07706, -0.06555] | Preliminary |
| BB-E10 | NBA player points distribution (unconditional) | 104072 | crps | 2.15299 | 2.08769 | -0.06530 [-0.07359, -0.05811] | Preliminary |
| BB-E11 | NBA player rebounds distribution (unconditional) | 104072 | crps | 0.88054 | 0.85913 | -0.02141 [-0.02443, -0.01890] | Preliminary |
| BB-E12 | NBA player assists distribution (unconditional) | 104072 | crps | 0.59184 | 0.57726 | -0.01458 [-0.01627, -0.01306] | Preliminary |
| BB-E13 | NBA player three-pointers made distribution (unconditional) | 104072 | crps | 0.37477 | 0.36878 | -0.00599 [-0.00669, -0.00534] | Preliminary |
| BB-E14 | NBA player three-point attempts distribution (unconditional) | 104072 | crps | 0.70467 | 0.68180 | -0.02287 [-0.02542, -0.02055] | Preliminary |
| BB-E15 | NBA player minutes distribution (unconditional) | 104072 | crps | 1.84274 | 1.71621 | -0.12653 [-0.14220, -0.11322] | Preliminary |
| BB-E16 | NBA player points+rebounds+assists joint distribution | 104072 | crps | 2.83459 | 2.82339 | -0.01120 [-0.01215, -0.01026] | Inconclusive |
| BB-E17 | NBA team win probability: injury adjustment vs roster-aware strength | 3013 | log_loss | 0.60539 | 0.59368 | -0.01172 [-0.01730, -0.00626] | Preliminary |
| BB-E18 | NBA team margin distribution: injury adjustment vs roster-aware strength | 3013 | crps | 8.02098 | 7.86364 | -0.15735 [-0.21403, -0.10143] | Preliminary |

## All models
- BB-E09 (validation / test log_loss): logit_status_recency 0.29826 / 0.28860; xgb 0.23236 / 0.21760
- BB-E10 (validation / test crps): baseline 2.19800 / 2.15299; glm_hier_opp 2.19224 / 2.14745; minutes_rate_boost 2.13853 / 2.08769; boost_no_absence 2.17462 / 2.12874; quantile_boost 2.14346 / 2.09149
- BB-E11 (validation / test crps): baseline 0.89707 / 0.88054; glm_hier_opp 0.89527 / 0.87893; minutes_rate_boost 0.87770 / 0.85913; boost_no_absence 0.88983 / 0.87300; quantile_boost 0.88965 / 0.86963
- BB-E12 (validation / test crps): baseline 0.59225 / 0.59184; glm_hier_opp 0.58969 / 0.58852; minutes_rate_boost 0.57999 / 0.57726; boost_no_absence 0.58633 / 0.58520; quantile_boost 0.59076 / 0.58707
- BB-E13 (validation / test crps): baseline 0.36509 / 0.37477; glm_hier_opp 0.36437 / 0.37428; minutes_rate_boost 0.36028 / 0.36878; boost_no_absence 0.36278 / 0.37189
- BB-E14 (validation / test crps): baseline 0.68177 / 0.70467; glm_hier_opp 0.67914 / 0.70261; minutes_rate_boost 0.66262 / 0.68180; boost_no_absence 0.67301 / 0.69547
- BB-E15 (validation / test crps): baseline 1.90927 / 1.84274; minutes_boost 1.79584 / 1.71621; quantile_boost 1.86727 / 1.78591; boost_no_absence 1.86814 / 1.79870
- BB-E16 (validation / test crps): independent 2.91818 / 2.83459; shared_minutes 2.90492 / 2.82271; shared_minutes_gamma 2.90505 / 2.82339; direct_total_nb 2.90069 / 2.81928
- BB-E17 (validation / test log_loss): full 0.62761 / 0.60539; full_plus_injury 0.62313 / 0.60228; full_plus_roster_box 0.61800 / 0.59526; full_plus_roster_wowy 0.61640 / 0.59342; full_plus_roster_wowy_injury 0.61638 / 0.59368; full_plus_roster_box_injury 0.61792 / 0.59526; full_plus_injury_H6 0.62515 / 0.60303; full_plus_roster_wowy_injury_H6 0.61827 / 0.59539; full_plus_injury_H24 0.62607 / 0.60441; full_plus_roster_wowy_injury_H24 0.61944 / 0.59735
- BB-E18 (validation / test crps): full 7.68617 / 8.02098; full_plus_injury 7.63078 / 7.96837; full_plus_roster_box 7.57558 / 7.88390; full_plus_roster_wowy 7.55990 / 7.85897; full_plus_roster_wowy_injury 7.55610 / 7.86364; full_plus_roster_box_injury 7.57131 / 7.88451; full_plus_injury_H6 7.65340 / 7.99006; full_plus_roster_wowy_injury_H6 7.57862 / 7.89474; full_plus_injury_H24 7.66516 / 8.00995; full_plus_roster_wowy_injury_H24 7.59310 / 7.92624

## Hypotheses
- BB-H17 (Preliminary): A missing high-usage player raises teammates' minutes and usage. 2019-2024: starters min +0.56 [+0.38, +0.74] (n=8446, resid sd ratio 1.053), use +1.49 [+1.38, +1.60] (n=8446, resid sd ratio 1.064), pts +1.29 [+1.15, +1.43] (n=8446, resid sd ratio 1.029); bench min +3.10 [+2.86, +3.33] (n=13360, resid sd ratio 1.181), use +1.73 [+1.59, +1.87] (n=13360, resid sd ratio 1.217), pts +1.72 [+1.57, +1.87] (n=13360, resid sd ratio 1.164); 2025-2027: starters min +0.55 [+0.31, +0.80] (n=4171, resid sd ratio 1.029), use +1.33 [+1.18, +1.48] (n=4171, resid sd ratio 1.018), pts +1.08 [+0.87, +1.29] (n=4171, resid sd ratio 1.007); bench min +3.04 [+2.68, +3.45] (n=6769, resid sd ratio 1.153), use +1.70 [+1.51, +1.94] (n=6769, resid sd ratio 1.192), pts +1.65 [+1.43, +1.90] (n=6769, resid sd ratio 1.154)
- BB-H18 (Preliminary): Boosted minutes x boosted rate with availability beats a tuned shrunk EW rate x minutes. 
- BB-H19 (Inconclusive): Shared minutes and a game factor improve the pts+reb+ast distribution over independence. 
- BB-H20 (Preliminary): Roster-aware strength (expected minutes x impact) beats the tuned team baseline. 
- BB-H21 (Inconclusive): Opponents score more when a high-usage player is out (defence/pace effect). 2019-2024: pts +0.18 [+0.08, +0.27] (n=22019, resid sd ratio 1.002), min +0.16 [+0.02, +0.29] (n=22019, resid sd ratio 1.027); 2025-2027: pts +0.23 [+0.10, +0.38] (n=11038, resid sd ratio 1.0), min +0.34 [+0.13, +0.58] (n=11038, resid sd ratio 1.036)
- BB-H22 (Inconclusive): Teammates' points distributions widen when a high-usage player is out. 2019-2024: starters sd ratio 1.029, bench 1.164; 2025-2027: starters sd ratio 1.007, bench 1.154
- BB-H23 (Preliminary): A boosted participation model beats a logistic model on status and recent participation. 

BB-H17, H21 and H22 come from an exploratory residual analysis (`phase2/absence.py`) that was not pre-registered; the
thresholds are the author's.

## Reading
- Player models: boosted minutes with availability times boosted rates cleared the pre-registered minimum for
  participation, points, rebounds, assists, 3PM, 3PA and minutes. Removing injury and teammate availability gives back a
  large part of the gain (see boost_no_absence above).
- Joint points+rebounds+assists: shared minutes and a game factor beat independence, but by less than the minimum
  (Inconclusive). On validation the simpler direct total was best and is what the plugin uses.
- Team models: roster-aware strength improves on both the tuned team baseline and the simple injury adjustment
  (BB-E17/E18). Smaller gains remain at the 6h and 24h information cutoffs.
- Interval coverage for count and minutes forecasts is above nominal on the test block; the unconditional targets have a
  large atom at zero and discrete support, so coverage was not calibrated further.

## Prospective use (`labs/basketball/prospective.py`)
- NBA `nba-v2.1`: games from BB-E17 (p_home) and BB-E18 (margin), totals from BB-E03; players from the
  validation-selected models of BB-E09..E16. Records made under `nba-v2.0` (simpler player models, BB-E08 games) stay
  in the ledger and are a different model.
- NCAAM `ncaam-v2.0`: unchanged.
- Tested with `apex.daily.run_plugin` for forecasts and player outcomes; the ledger was not written.

## Amendments
A player appearing twice in one game after a trade is kept once (report-listed row); see the prereg amendment, made
before any test metric was computed.

## Not completed
- No Phase II NCAAM research (no new features, player models or injury information).
- No lineup or on-off (RAPM) data; impact values are box-score and with-or-without based, not causal.
- No confirmed starting lineups or minute restrictions; no prospective scoring of Phase II yet.
- No independent audit. The NBA simulator export does not use the roster-aware model.
- The pre-registered secondary "rows where the player appeared" was not tabulated separately (the group__appeared column
  is saved in the predictions for the auditor).

## Reproduce
`uv run python -m labs.basketball.phase2.<m>` for m in research, exp_player, choose, exp_team, absence, hypotheses,
export, report. exp_player checkpoints per season under `data/processed/basketball/phase2/season_tables_*.pkl`; research
deletes them, so the full sequence refits (about 90 minutes on this shared machine).
