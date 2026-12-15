# Intelligence Phase II (2026-12-14)

Does timestamped public information improve forecasts? Phase II built the archive that can answer this cleanly and
ran three history-based tests. All results are unaudited. Nothing here is evidence of beating a market or betting
advice. Splits and rules: `intelligence_phase2_prereg.md`, written before the test metrics.

## 1. Pre-game archive (`labs/intelligence/prospective.py`)
`forecasts()` snapshots sources, appends rows to `data/processed/pregame/*.jsonl`, refreshes
`artifacts/export/intelligence.json`, and returns `[]`. First snapshot 2026-12-14 22:25 UTC, no source errors.

| File | Sources | Rows in first snapshot |
|---|---|--:|
| injuries | NBA official report PDF (own parser), ESPN NBA/NFL, nflverse NFL report | 1,035 |
| starters | NBA.com daily lineups (Expected/Confirmed), nflverse listed QBs | 144 |
| depth | ESPN NFL depth charts (once per UTC day) | 421 |
| transactions | ESPN NBA/NFL (new items only after the first run) | 200 |
| weather | Open-Meteo forecasts for outdoor NFL games | 11 |

- Every row has `retrieved_at` (ours) and `published_at` (the source's, or null). Raw files are immutable.
- Snapshots happen only when the module or `python -m apex.daily` runs; no scheduler was created. Value depends on
  running it several times a day, especially in the last hours before tip/kickoff. About 12 MB of raw data per run
  (ESPN NFL injuries dominate), plus about 8 MB of depth charts once a day.
- The first snapshot (20261214T222536Z) has a parser defect: many NBA official rows lack matchup and event id. It was
  fixed before the second snapshot; rows are append-only and were left as written (the raw PDF can be re-parsed).
- Not collected: nfl.com (terms prohibit systematic retrieval), NFL gameday inactives, NCAAM, MLB (off-season),
  beat reporting and social. NBA/Open-Meteo terms are non-commercial only; NBA terms bar gambling use.

## 2. Monid and news/social design
`monid_inventory.md`: provider inventory, architecture, and a paid-trial design (NBA reporter posts and
participation; about $3-15, suggested cap $20) for the founder. Only $0 endpoints were run.

## 3. Experiments (test, from `apex.scoring`/bootstrap; negative is better)
| ID | Question | n | Baseline | Primary | delta [95% CI] | Status |
|---|---|--:|--:|--:|---|---|
| INT-E05 | NFL total, 24h+ weather forecast vs scoring ratings (CRPS) | 499 | 7.610 | 7.519 | -0.091 [-0.165, -0.021] | Preliminary |
| INT-E06 | NBA win, late changes vs report 6h before tip (log loss) | 2,503 | 0.5937 | 0.5920 | -0.0017 [-0.0040, +0.0005] | Inconclusive |
| INT-E07 | same, margin (CRPS) | 2,503 | 7.837 | 7.818 | -0.019 [-0.042, +0.003] | Inconclusive |
| INT-E08 | NFL win, report-informed QB vs previous starter (log loss) | 852 | 0.6309 | 0.6287 | -0.0022 [-0.0066, +0.0021] | Inconclusive |
| INT-E09 | same, margin (CRPS) | 854 | 7.183 | 7.164 | -0.019 [-0.053, +0.009] | Inconclusive |

**Weather (a).** A forecast is nearly as useful as hindsight: observed (ERA5) weather gave -0.104 [-0.198, -0.015],
the day-ahead forecast -0.091, the three-day forecast -0.090 [-0.173, -0.008]; day-ahead minus observed +0.013
[-0.034, +0.064]. Mean absolute wind difference from ERA5: 2.0 mph (day-ahead), 2.4 (three days). By season the
primary delta was +0.042 (2024), -0.129 (2025), -0.222 (2026, partial), so it is not stable. The closing total
(benchmark) is 0.26 CRPS better than the ratings, far more than weather adds. Coefficients fitted on all data:
-0.36 points per mph of wind, -9.8 per inch of precipitation in the kickoff window.

**Late NBA changes (b).** Same sign in every test season and at a 24h early cutoff (margin -0.036 [-0.064, -0.008],
secondary), but small and not separable from zero in the primary. 2026-27 alone: -0.0020 [-0.0071, +0.0035],
n=314. 71% of games had some change between the two snapshots. This does not show that late news is worthless;
it shows that at game level, after the 6h report, the remaining value is below about 0.004 log loss.

**NFL quarterback knowledge (c).** The previous-starter rule names the right QB in 88.7% of team-games (2006-2024),
the report-informed rule in 90.2%. Actual starter (hindsight) minus report-informed: log loss -0.0055
[-0.0119, +0.0007], CRPS -0.057 [-0.110, -0.008]. So on margin, a measurable part of QB value needs knowledge
beyond official designations (benchings, returns, announcements): the case for archiving announced starters.
Where the two expectations differed (68 test games) the point estimate was -0.028 log loss, far too few to judge.

## Limits
- Injury archives are retrospective; their stamps do not prove what was visible. Only the new archive fixes that.
- NBA 2024-25 and 2025-26 and NFL 2022-24 were seen in Phase I. Only 2026-27 NBA (314 eligible games) was new to
  this lab's comparisons.
- Late-change features use official reports only; gameday lineup confirmations have no usable history here (the
  NBA.com lineup files exist for past dates but carry only a last-update stamp, which may be after tip).

## Next actions
Run the archive on a schedule; independent audit of INT-E05..E09; after a few weeks, score Expected-to-Confirmed
lineup changes and late downgrades with true retrieval times; add NFL inactives if a permitted source is found;
founder decision on the reporter-post trial and on terms (ESPN, NBA.com, X).

## Reproduce
`uv run python -m labs.intelligence.phase2.late_nba`, `... .weather_totals`, `... .qb_nfl`;
`uv run python -m labs.intelligence.prospective`; `uv run python -m labs.intelligence.feed`.
