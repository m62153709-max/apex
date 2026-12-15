# NFL lab pre-registration (written 2026-12-13 ET, before any test metric was computed)

## Splits (chronological, walk-forward)
- Train: seasons 2006-2017. Validation: 2018-2021 (all tuning and model selection). Test: 2022-2026
  (2026 only games with final results at download time).
- Coefficients for season S are fit on seasons < S only. Sequential ratings update game by game using prior games.
- Elo, EWMA half-lives, shrinkage and regularisation are chosen on validation, then frozen.
- Player experiments: same season splits.

## Experiments, baseline, primary, loss, minimum meaningful effect (primary minus baseline)
| ID | Task | Baseline | Primary | Loss | Min effect |
|---|---|---|---|---|---|
| NFL-E01 | home win, rating ladder | home_rate | elo (MOV + offseason regression) | log loss | -0.010 |
| NFL-E02 | home win, full feature model + ablations | elo | logit_full | log loss | -0.005 |
| NFL-E03 | home win, gradient boosting | logit_full | gbm | log loss | -0.005 |
| NFL-E04 | home win, QB adjustment | elo | elo_qb | log loss | -0.005 |
| NFL-E05 | home margin distribution (Gaussian) | constant | ridge_margin | CRPS | -0.20 pts |
| NFL-E06 | total points distribution (Gaussian) | constant | ridge_total | CRPS | -0.10 pts |
| NFL-E07 | P(abs margin = 3,6,7,10) | gaussian_disc | keynumber | log loss | -0.005 |
| NFL-E08 | QB passing yards distribution | roll8 | ridge | CRPS | -1.0 yd |
| NFL-E09 | receiving yards distribution | roll8 | ridge | CRPS | -0.3 yd |

The de-vigged closing moneyline / spread / total appear only as benchmark prediction columns, never as features.

## Status rule (applied by code)
Preliminary: test 95% CI entirely below 0 and mean at least the minimum effect. Rejected: mean >= 0.
Otherwise Inconclusive. Authors never claim more.

## Fixed rules
- Binary y = home team wins; ties excluded from binary tasks.
- Ledger p_home comes from whichever of {elo, elo_qb, logit_full, gbm} has the lowest validation log loss.
- Secondary (reported, not decisive): discrete CRPS / exact-margin log score for key-number margins; ablations
  (EPA, QB, rest, travel, weather/roof).

## Known compromises declared in advance
- Historical starting-QB identity and temperature/wind are taken from the final schedule file (observed values),
  which is slightly more than is known days ahead. Ablations show how much they matter.
- Player experiments condition on the player actually appearing.

## Amendments made after test results were seen
1. NFL-E08: the first run kept listed QBs who never appeared (56 across 2006-2026, entered as 0 yards), contrary to
   "condition on the player actually appearing". Those rows were removed and E08 rerun (first run: ridge minus roll8
   CRPS -1.84 [-2.46,-1.22], n=2690). E09 was rerun with the same specification; its QB-yardage feature shares that history, so it moved slightly (first run -0.653). The schedule file's QB field is therefore not always the
   actual starter; game models use it as published.
2. The ledger uses gbm (lowest validation log loss, as registered) although logit_full was better on test.
3. Not registered: ewma as a second player baseline; ablation hypotheses are judged by whether the CI excludes 0.
