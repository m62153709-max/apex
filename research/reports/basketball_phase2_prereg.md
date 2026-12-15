# Basketball Phase II pre-registration (written 2026-12-14, before any Phase II test metric)

## Data and population
- NBA player-games 2012-2027 (season = end year), release box scores plus ESPN summaries through 2026-12-13 US time.
- Unconditional population: for each team-game, every player who appeared for that team in one of its previous 10
  games, plus anyone on the team's official injury report for the game. Outcome is 0 for those who did not play.
  Players appearing for a team for the first time and not on the report are outside the population.
- Injury information: latest official report published at least H hours before tip (primary H=1; also 6, 24).

## Splits
Walk-forward by season: each season is predicted by models fitted on earlier seasons only (status-aware models from
2019, minutes/rate learners from 2015). Validation 2023-2024 (all tuning), test 2025-2027. Team experiments:
training from 2019, validation 2022-2024, test 2025-2027. 2023-2027 was already scored in Phase I (BB-E04/05/08),
so these test seasons are NOT fresh; only the prospective ledger is clean.

## Primary comparisons (loss difference primary minus baseline, date-clustered bootstrap; negative is better)
| id | target | loss | baseline | pre-registered primary | minimum meaningful effect |
|---|---|---|---|---|---|
| BB-E09 | p_play | log loss | logistic on status, recent participation | xgboost | 0.005 |
| BB-E10 | points pmf | CRPS | shrunk EW per-minute rate x tuned minutes, NB | boosted minutes x boosted rate | 0.03 |
| BB-E11 | rebounds pmf | CRPS | same form | same form | 0.01 |
| BB-E12 | assists pmf | CRPS | same form | same form | 0.008 |
| BB-E13 | 3PM pmf | CRPS | same form | same form | 0.003 |
| BB-E14 | 3PA pmf | CRPS | same form | same form | 0.008 |
| BB-E15 | minutes quantiles | CRPS | tuned minutes projection + empirical residuals | boosted projection + residuals | 0.10 |
| BB-E16 | pts+reb+ast pmf | CRPS | independent convolution of primary marginals | shared minutes + shared gamma factor | 0.03 |
| BB-E17 | home win, H=1 | log loss | logit_full (BB-E01 features) | logit_full + roster-aware strength | 0.003 |
| BB-E18 | home margin, H=1 | CRPS | ridge_full | ridge_full + roster-aware strength | 0.03 |

Secondary (reported, not decisive): hierarchical/opponent/pace GLM rate; direct quantile boosting; ablation without
teammate/status features; simple injury adjustment (BB-E08 form) vs roster-aware; H=6 and H=24; rows where the
player appeared. All player stat models share the same p_play, so E10-E16 isolate the stat model.
Status set by the author: Preliminary if the 95% CI excludes zero in the right direction and the effect reaches the
minimum, Inconclusive if the CI includes zero or the effect is smaller, Rejected if the primary is worse.

## Operational selection
The prospective plugin uses, per target, the model with the lowest VALIDATION loss.

## Amendment 2026-12-15 (before any Phase II test metric was computed)
A traded player could appear twice in one game (old team's recent rotation and new team's injury report). Player
experiments keep only the report-listed row. 45 player-games affected across all seasons; the rule is pre-game.
