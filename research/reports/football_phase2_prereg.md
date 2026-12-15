# NFL Phase II pre-registration (written 2026-12-14, before any Phase II test metric was computed)

## Splits
- Validation 2018-2021 (all tuning and primary-model selection). Test 2022-2026 (2026 partial).
- Train: games 2006-2017 (roster-feature model: 2013-2017, snap counts start 2012); players 2013-2017.
- Every season is refit walk-forward on earlier seasons only.
- Test seasons were seen in Phase I (game models; passing and receiving yards). They are not fresh. Rushing,
  receptions, workload and participation have not been scored before by this lab, but share the same seasons.
  Only prospective results are fully clean.

## Status rule
Rejected if the test loss difference (primary minus baseline) is >= 0. Preliminary if the date-clustered 95% CI is
below 0 and the difference is at least the minimum effect. Otherwise Inconclusive.

## Experiments
| id | task | baseline | primary | metric | minimum effect |
|---|---|---|---|---|---|
| NFL-E10 | home win | Phase I elo_qb | tuned QB-aware Elo (tuned on validation) | log loss | -0.005 |
| NFL-E11 | home win | NFL-E10 tuned QB Elo | logistic on its logit plus roster features; feature set (injury availability, OL continuity, or both) chosen on validation | log loss | -0.003 |
| NFL-E12 | pass yds | tuned shrunk rate x expected opportunities, empirical conditional quantiles | chosen on validation among quantile xgboost, workload-efficiency Monte Carlo, their quantile average | CRPS (9 quantiles) | 1% of baseline |
| NFL-E13 | rush yds | same | same | CRPS | 1% |
| NFL-E14 | rec yds | same | same | CRPS | 1% |
| NFL-E15 | receptions | same | same | CRPS | 1% |
| NFL-E16 | targets | same | same | CRPS | 1% |
| NFL-E17 | carries | same | same | CRPS | 1% |
| NFL-E18 | pass attempts | same | same | CRPS | 1% |
| NFL-E19 | offensive snaps | same | same | CRPS | 1% |
| NFL-E20 | p(play) | logistic on previous-game roles and report status | xgboost on the full participation feature set | log loss | -0.005 |
| NFL-E21 | joint: QB pass yds and top receiver rec yds both above forecast medians | product of marginal probabilities (independence) | Gaussian copula with correlation estimated on earlier seasons | log loss | -0.003 |

Hypotheses: NFL-H15 (E10), H16/H17 (E11: injuries, OL continuity), H18-H21 (E12-E15), H22 (E16-E19), H23 (E20),
H24 (E21).

## Populations
- Candidates: QB/RB/FB/WR/TE with at least one offensive snap in any of the team's previous 4 games, not seen with
  another team since. Built from information before the game.
- E13-E17, E19: conditional on playing (offensive snaps > 0); rushing: players with recent carries (EWMA >= 1);
  receiving: recent targets (EWMA >= 1). E12/E18: the schedule file's listed starting QB, conditional on appearing
  (announced-starter assumption; the listed starter matches the actual one about 99% of the time).
- E20: all candidates. The listed-starter field is not a feature (it is partly post-hoc).
- Unconditional results (mixture of p_play and the conditional quantiles) are reported as a secondary analysis.

## Injury information
Rows with a `date_modified` stamp at or after kickoff are dropped. 2025-2026 files have no stamp; the final report
designation is used and this is a stated weakness.
