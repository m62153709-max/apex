# Tennis lab report (2026-12-13)

All statuses are the author's (not audited). Non-commercial research use only; no betting advice.

## Data and provenance
| Source | Use | Terms | Note |
|---|---|---|---|
| stats.tennismylife.org `/data/YYYY.csv`, `YYYY_wta.csv` | ATP + WTA results and serve statistics, 2000-2026 (80,340 ATP and 72,211 WTA modelled matches) | Personal, educational, non-commercial research only; no commercial use or redistribution of raw files | Public download links on the site's database page |
| JeffSackmann/tennis_MatchChartingProject | Point-by-point | CC BY-NC-SA 4.0 | Volunteer-charted |
| Aneeshers/tennis-sackmann-archive | Cross-check only (ATP/WTA through 2026-05) | CC BY-NC-SA 4.0, attribution Jeff Sackmann | Unofficial mirror of the removed repositories |

- The TML GitHub repository's 2026 file stops in January; the website has the full season. The files already
  downloaded from GitHub (`data/raw/tennis/tml/`) are not used.
- The site's `robots.txt` disallows `/api/` for crawlers. I queried `/api/data-files` once (the page itself gives it
  in its download commands); `labs.tennis.download` uses only the `/data/` links.
- tennis-data.co.uk (Cloudflare 403) was not accessed. No market data is used anywhere.
- **Integrity** (`labs/tennis/results_integrity.json`, matched rows 2000-2026): score agreement with the mirror is at
  least 98.7% in every tour-year; serve-point totals agree at a median 99.65% (ATP) and 99.7% (WTA).
  **Exception: WTA 2015 serve points agree on only 53%** (training period). The two compilations are not fully
  independent, so this does not verify either against official records.

## Method
- Player A is the alphabetically first name. Matches are ordered by tournament start date, then round. Features are
  read before state updates; `test_leakage.py` flips and truncates results to check this.
- Warm-up 2000-2004, train 2005-2020, validation 2021-2023, test 2024 to 2026-11. Pre-registration:
  `research/reports/tennis_prereg.md`.
- Point model: opponent-adjusted serve/return deviations by surface with shrinkage and 180-day half-life (the grid
  minimum, so possibly still too long), fed into an analytic point-game-set-match chain (`markov.py`), checked
  against point-by-point Monte Carlo (`test_markov.py`).

## Results (copied from `apex.scoring`; delta = primary minus baseline, negative is better)
| ID | Question | n test | Baseline | Primary | Delta [95% CI] | Status |
|---|---|--:|--:|--:|---|---|
| E01 | ATP winner: logistic vs Elo (log loss) | 8,786 | 0.6310 | 0.6066 | -0.0244 [-0.0307, -0.0183] | Preliminary |
| E02 | WTA winner: logistic vs Elo | 7,814 | 0.6246 | 0.6060 | -0.0187 [-0.0234, -0.0141] | Preliminary |
| E03 | ATP winner: Markov vs blended Elo | 8,786 | 0.6283 | 0.6301 | +0.0018 [-0.0030, +0.0066] | Rejected |
| E04 | WTA winner: Markov vs blended Elo | 7,814 | 0.6211 | 0.6248 | +0.0037 [-0.0012, +0.0089] | Rejected |
| E05 | ATP total games (CRPS) | 8,472 | 3.7546 | 3.8485 | +0.0939 [+0.0520, +0.1369] | Rejected |
| E06 | WTA total games (CRPS) | 7,580 | 3.3228 | 3.4472 | +0.1244 [+0.0874, +0.1622] | Rejected |
| E07 | ATP deciding set (log loss) | 8,472 | 0.6325 | 0.6408 | +0.0083 [+0.0023, +0.0147] | Rejected |
| E08 | WTA deciding set | 7,580 | 0.6458 | 0.6543 | +0.0084 [+0.0014, +0.0156] | Rejected |
| E09 | ATP points: momentum/pressure vs iid | 296,888 | 0.6462 | 0.6461 | -0.0001 [-0.0001, -0.0000] | Rejected (below 0.0005) |
| E10 | WTA points: momentum/pressure vs iid | 199,056 | 0.6792 | 0.6792 | -0.0000 [-0.0001, +0.0000] | Rejected |

### Match-winner models (test log loss / accuracy)
| Model | ATP | WTA |
|---|---|---|
| Ranking | 0.6287 / 64.4% | 0.6278 / 63.8% |
| Elo | 0.6310 / 63.9% | 0.6246 / 64.8% |
| Surface Elo | 0.6403 / 63.2% | 0.6330 / 63.9% |
| Blended Elo | 0.6283 / 64.0% | 0.6211 / 65.1% |
| Logistic (all features) | 0.6066 / 66.5% | 0.6060 / 66.5% |
| Gradient boosting | 0.6061 / 66.5% | 0.6048 / 66.4% |

Raw Markov calibration error is 0.054 (ATP) and 0.055 (WTA): it is overconfident. A fitted slope (`markov_recal`,
secondary) gives 0.6188 / 0.6122.

**Read E01/E02 with care.** The Elo baseline is weak here (main-tour matches only; on ATP it does not beat the
ranking). The logistic model's advantage over ranking is also large, but a stronger Elo with qualifying and
Challenger matches would probably narrow the Elo gap.

### Ablations (logistic, full minus ablated, test log loss; negative means the group helps)
| Group | ATP | WTA | Verdict |
|---|--:|--:|---|
| Surface (surface Elo + surface serve/return) | -0.0037 | -0.0031 | helps |
| Age | -0.0036 | -0.0018 | helps |
| Serve/return | -0.0027 | -0.0020 | helps |
| Head-to-head | -0.0006 | -0.0004 | negligible |
| Rest | +0.0007 | -0.0002 | none detected |
| Form | +0.0000 | -0.0002 | none detected |
| Fatigue/workload | -0.0000 | +0.0003 | none detected |

Null results for rest and fatigue apply only to these coarse, tournament-start-date measures.

### Total games (exact discrete CRPS / 80% coverage, randomised PIT)
| Model | ATP | WTA |
|---|---|---|
| Historical by surface and best-of | 3.710 / 0.809 | 3.276 / 0.813 |
| Markov, serve/return | 3.752 / 0.760 | 3.346 / 0.750 |
| Markov, Elo gap at tour serve level | 3.860 / 0.745 | 3.404 / 0.736 |
| Markov, Elo gap at player serve level | 3.836 / 0.751 | 3.406 / 0.734 |

The iid chain gives intervals that are too narrow and does worse than a lookup table. Plausible reasons (untested):
serve level varies from match to match, and uncertainty in the serve estimates is not propagated.

### Is the iid-points assumption wrong? (test-period charted matches)
| Effect | ATP (1,846 matches) | WTA (1,478 matches) |
|---|---|---|
| Momentum: after winning vs losing own previous serve point | +0.38 pp (p=0.035) | +0.42 pp (p=0.046) |
| Server at break point vs all points | -0.86 pp (p=0.003) | -0.78 pp (p=0.012) |

Both deviations point the same way on both tours, but both are below the pre-registered 1 pp. Momentum is Rejected
as practically negligible; the break-point effect is Inconclusive. The break-point null is a simulation whose error on
synthetic iid data was up to about 0.3 pp. iid remains a reasonable approximation for point outcomes; it is not the
demonstrated cause of the poor totals forecasts.

## Hypotheses
15 in `research/hypotheses/tennis.json`. Preliminary: H03 (multivariate beats Elo), H07 (age), H14 (serve/return),
H15 (surface). Rejected: H05, H06, H09, H10, H11, H13. Inconclusive: H01, H02, H04, H08, H12. H02 is a real but
small gain (-0.0027 ATP, -0.0036 WTA, under 0.003 on ATP).

## Prospective forecasts
None recorded. The last event in the live files (Next Gen ATP Finals) ended on 2026-12-13 and the WTA live file is
empty.

## Dashboard export
`artifacts/export/sports/tennis.json`: top 100 recently active players per tour, Hard/Clay/Grass. It runs the Markov
model (not the better logistic model). Tour serve levels are the latest tracker values folded into one mean per
surface, so only same-tour matchups are meaningful. Some ratings are months old (see `last_match_week`).

## Limitations
- Tournament-start dates only; no injuries, withdrawal risk, weather or balls.
- No qualifying, Challenger or ITF history.
- Third-party compilations; non-commercial terms restrict any product use of data or derived forecasts.
- Test-fold ML fits use 2005-2023; hyper-parameters were chosen on 2021-2023.

## Next actions
1. Independent audit of E01/E02, especially the size of the gain over Elo.
2. Add qualifying/Challenger history and test a margin-aware Elo as a stronger baseline.
3. Propagate serve-estimate uncertainty and match-day variation into the chain; re-test totals on new data.
4. Start prospective forecasts when the 2027 season draws are published.

## Reproduce
```
uv run python -m labs.tennis.download
uv run python -m labs.tennis.pipeline
uv run python -m labs.tennis.experiments --stage test
uv run python -m labs.tennis.iid --stage test
uv run python -m labs.tennis.export
uv run python -m labs.tennis.integrity
uv run pytest labs/tennis -q
```
