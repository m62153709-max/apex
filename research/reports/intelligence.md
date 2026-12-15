# Alternative intelligence: does public information improve forecasts? (2026-12-13)

**Short answer.** Official injury reports improved forecasts over a results-only Elo baseline: clearly in the NBA,
modestly in the NFL. All four experiments are Preliminary and await audit. Nothing else (beat reporting,
speculation, weather) was tested. This is not evidence of beating a market, and is not betting advice.

## Data
| Source | Use | Scale |
|---|---|---|
| nflverse injuries 2013-2024 | NFL features | 38,887 rows with a game status; 38,872 used |
| nflverse snap_counts (`snap_counts_new_*`) 2012-2024 | player role | per player-game |
| nflverse/nfldata games.csv | results, kickoff, Elo | 1999-2024 |
| sportsdataverse `nba_stats_injury_report` 2018-19..2025-26 | NBA features | 1.29M matched snapshot rows |
| sportsdataverse NBA schedules, player game logs, ESPN tip times | results, role, cutoff | 10,231 games, 9,411 eligible |

Exclusions. NFL: 11 rows stamped at/after kickoff, 2 without a game, 0 missing stamps in 2013-2024. 2009 stamps are
almost all missing; 2025 and 2026 files have no `date_modified`, so those seasons are unusable here. NBA: games
without a submitted report for both teams at the cutoff are dropped for all models (coverage is low in 2018-19 and
in recent playoffs); 4 games lack a tip time; 1,231 listed rows lack a player id and get no weight.

## Method
Splits, primaries and thresholds: `intelligence_prereg.md`, written before test metrics. NFL cutoff: strictly before
kickoff. NBA cutoff: last official snapshot at least 30 minutes before tip. NFL weights = status prior x snap share
over the player's last 4 appearances (QB, offence, defence separately). NBA = status prior x recent minutes and
points, with and without weighting by recent participation. `snap_counts` provide the role; depth charts were not used.

## Results (test, from `apex.scoring`; negative delta is better)
| ID | Target | n | Elo | + injuries | delta [95% CI] | Threshold |
|---|---|--:|--:|--:|---|---|
| INT-E01 | NFL win, log loss | 852 | 0.6339 | 0.6270 | -0.0069 [-0.0127, -0.0008] | -0.003 met |
| INT-E02 | NFL margin, CRPS | 854 | 7.2123 | 7.1474 | -0.0650 [-0.1275, -0.0057] | -0.05 met |
| INT-E03 | NBA win, log loss | 2,559 | 0.6038 | 0.5894 | -0.0144 [-0.0194, -0.0094] | -0.003 met |
| INT-E04 | NBA margin, CRPS | 2,559 | 8.0307 | 7.8592 | -0.1715 [-0.2281, -0.1191] | -0.05 met |

NFL closing line, benchmark only: log loss 0.6071, CRPS 6.965. The injury model closes only a small part of the gap,
so this information is evidently already reflected in prices. No NBA market benchmark was available.

**Ablations (test delta vs Elo).**
- NFL win: QB only -0.0044 [-0.0091, +0.0006]; non-QB only -0.0026 [-0.0067, +0.0016]; unweighted count -0.0023
  [-0.0052, +0.0006]. No single group is separately established.
- NFL margin: QB only -0.050 [-0.098, -0.005]; non-QB only -0.018 [-0.053, +0.015].
- NBA win: all listed minutes -0.0117; recently-active minutes -0.0090; unweighted count -0.0053.

## Weak points
- NFL evidence is fragile: CIs barely exclude zero, validation CIs include zero (win -0.0036 [-0.0083, +0.0013]),
  and the margin gain is absent in 2022 (6.620 to 6.629) and 2023 (7.668 to 7.675); it comes mostly from 2024.
- Both archives were compiled after the fact. `date_modified` / `report_datetime` are stamps, not proof of what was
  visible then. NBA stamps were read as US Eastern.
- The baseline is deliberately simple (no QB or roster ratings); part of the gain may vanish against a stronger one.
- NFL injury reports omit IR/PUP players. Status weights are fixed priors.
- Post-hoc only (`labs.intelligence.sensitivity`): the NBA win gain stayed at -0.0134 (6h cutoff, n=2,189) and
  -0.0140 (18h, n=1,801). The eligible games differ by cutoff.

## Current feed
`artifacts/export/intelligence.json`: official designations, sourced reporting, two speculation items and Open-Meteo
forecasts for outdoor NFL games. Every item has `validated_signal: false` because nothing is audited;
`signal_validation` states what was tested. Observed problems: ESPN's NBA status field contradicts its own notes for
some players; several Monday NBA team reports were not yet submitted; NFL Week 15 designations do not exist yet.
Monid: only TinyFish free search and fetch, inspected and billed at $0.

No prospective forecasts were written to the ledger (not part of this task).

## Reproduce
`uv run python -m labs.intelligence.data`, then `... .nfl test`, `... .nba test`, `... .weather`, `... .export`.
Downloads are cached; feed retrievals are a snapshot and their URLs serve newer content later.

## Next actions
Independent audit (timestamp handling first); archive official and ESPN reports with retrieval time from now on;
preregister an earlier-cutoff NBA test; retest NFL against a QB-adjusted baseline; test archived wind forecasts on totals.
