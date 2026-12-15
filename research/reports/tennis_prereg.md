# Tennis lab pre-registration (written before any test-block metric was computed)

## Splits (chronological, by season; late-December events count to the next season)
- Ratings warm-up 2000-2004; train 2005-2020; validation 2021-2023; test 2024 to 2026-12-13.
- Rating / serve-return states update online through every block (only past matches).
- For test predictions, ML and calibration fits are refit on 2005-2023 with hyper-parameters chosen on validation.
- ATP and WTA are separate experiments.

## What had been looked at
Validation metrics for E01-E08 and serve/Elo tuning (all on 2021-2023). The serve/return grid was extended once
(shorter half-life, larger surface prior) on validation; the chosen 180-day half-life is still the grid minimum.
On validation, Markov total-games and deciding-set distributions were WORSE than the historical-frequency
baseline; the primary models are kept unchanged.

## Experiments
| ID (ATP/WTA) | Task | Baseline | Primary | Metric | Minimum meaningful improvement |
|---|---|---|---|---|---|
| E01/E02 | match winner | overall Elo | logistic regression, all features | log loss | 0.003 |
| E03/E04 | match winner | blended surface Elo | raw Markov serve/return | log loss | 0.003 |
| E05/E06 | total games | historical pmf by surface x best-of | Markov serve/return | Gaussian CRPS | 0.05 games |
| E07/E08 | deciding set | historical rate by surface x best-of | Markov serve/return | log loss | 0.003 |
| E09/E10 | server wins point (charted matches) | prior skill + in-match running serve rate (iid) | baseline + momentum and pressure indicators | log loss | 0.0005 |

Decision rule (date-clustered paired bootstrap, 95% CI of primary minus baseline): Preliminary if the CI is below
zero and the mean improvement reaches the minimum; Rejected if the CI is above zero or even its optimistic end is
short of the minimum; otherwise Inconclusive.

Ablations (leave one group out, logistic and boosting): rank, surface, serve_return, form, fatigue, rest, age, h2h.
Secondary comparisons (not used for status): other rating models, Markov with Elo-implied skill gap, exact discrete
CRPS and randomised-PIT coverage.

## iid effect sizes (test-period charted matches, reported with null distributions)
- Momentum: P(win | won previous own serve point) - P(win | lost it), minus its mean under permutation of outcomes
  within match x server.
- Break points: server win rate at break points minus rate on all non-tiebreak service points, minus its mean under
  an iid game simulation with match x server probabilities (variance-corrected for sampling noise).
- Minimum meaningful effect: 1 percentage point, with the 95% null interval excluded.

## Known design limits
tourney_date is the tournament start (ordering by round); walkovers excluded; retirements count for the winner
market but are excluded from games/sets distributions.

## Changes after the test block was seen (none alters a model or a primary comparison)
- Ablation hypotheses (H04-H08, H14, H15) had no pre-registered threshold; 0.001 log loss on both tours was set
  in `labs/tennis/export.py`. Treat their statuses as exploratory.
- H01/H02/H13 are secondary comparisons labelled with the thresholds 0.003/0.003/0.003.
- Added a data cross-check script and re-centred the exported simulator ratings (predictions unchanged).
