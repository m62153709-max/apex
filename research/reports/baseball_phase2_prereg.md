# MLB Phase II pre-registration (written 2026-12-14, before any Phase II test metric)

## Splits
Train 2016-2021 (2015 warm-up only), validation 2022-2023, test 2024-2026 (regular season), except MLB-E18.
**2024-2026 were already seen in Phase I** (game, run, PA K/BB and batted-ball targets). The player-game targets here
were not scored before, but the seasons are not fresh. No fresh holdout exists until 2027.
All tuning (half-lives, shrinkage strengths, regularisation, park weight, dispersion) uses validation only.

## Participation labelling
- MLB-E08 (starter strikeouts): conditional on the pitcher starting. The actual starter stands in for the announced
  probable. Opposing lineup is projected from previous games (the actual lineup appears only in a labelled ablation).
- MLB-E09/10/11 (batter hits, walks, total bases): **pre-lineup, unconditional**. Rows are candidates (started in one of
  the team's previous 15 games); y = 0 if the player does not appear. p_start comes from previous games only.
- MLB-E12/13/14: **labelled post-lineup**: rows are actual starters with their actual slot (not available until lineups
  are posted).

## Experiments (negative delta = primary better; 95% date-clustered paired bootstrap)
| id | target | loss | baseline | primary | minimum effect |
|---|---|---|---|---|---|
| E08 | SP strikeouts pmf | CRPS | shrunk K/BF (log5 vs opposing team K rate) x shrunk-EWMA batters faced | PA multinomial over projected lineup x boosted workload model | -0.01 |
| E09 | batter hits pmf | CRPS | tuned shrunk split rates, log5 + park, x PA/participation model | multinomial logit PA model, same PA/participation | -0.001 |
| E10 | batter walks pmf | CRPS | same | same | -0.0005 |
| E11 | batter total bases pmf | CRPS | same | same | -0.002 |
| E12-14 | hits, walks, TB with actual lineup | CRPS | same | same | -0.001, -0.0005, -0.002 |
| E15 | PA outcome (7 classes) | multiclass log score (computed in the lab report; the central scorer's CRPS is over an arbitrary class order) | tuned log5 | multinomial logit | -0.001 |
| E16 | home win | log loss | logistic on tuned Elo + run differential, team rates, rest, park, rotation quality | baseline + today's starter minus rotation quality, times expected BF | -0.001 |
| E17 | team runs pmf | CRPS | NegBin GLM, same information as E16 baseline | baseline + opposing starter adjustment | -0.005 |
| E18 | team runs pmf with weather | CRPS | NegBin without weather | NegBin with day-ahead forecast weather | < 0 with CI below 0; "retains value" if gain >= 50% of the observed-weather gain |
| E19 | team hits pmf (actual lineup) | CRPS | independent convolution of the nine lineup slots | base-out game simulation with shared game effect | -0.01 |

E18 calibrates the forecast-to-scorer mapping on 2024 (validation) and tests 2025-2026.
Secondary columns (gbm, no-Statcast, batter-only, naive participation, etc.) are descriptive ablations.
Status rule: Preliminary if CI upper < 0 and mean <= minimum effect; Rejected if mean >= 0; otherwise Inconclusive.

## Amendments after first test run
2026-12-15, completing an interrupted run. No splits, baselines, primaries or thresholds changed.
- Before any E08-E14/E19 score existed: the batting-line merge in `players.py` now includes the team (a player listed
  for both teams of a suspended game was duplicated), and such rows get a team suffix in `event_id`.
- After test metrics: the leakage check failed for workload (2 of 43,186 probe rows). Cause: suspended games are keyed
  to their original date, so resumed-part statistics enter history early (36 of 27,619 games). Not fixed or rerun.
