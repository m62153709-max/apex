# Holdout inventory (Phase III validation workstream, 2026-12-15)

Question: are there legitimately accessible, never-modelled historical seasons that can serve as additional clean holdouts?
Method: read `DATA_CATALOG.md`, `data/manifests/*.jsonl`, every `research/reports/*prereg.md`, the lab loaders (year ranges) and
checked source availability with HEAD requests (no bulk download). New files were fetched only with `apex.data.fetch`
(provenance in `data/manifests/<sport>.jsonl`, 1 s pause), into the sources' usual folders for NBA/NCAAM/tennis (see the tennis row note) and into `data/raw/mlb/holdout_gl_pre2000/` for MLB. Raw files are immutable (chflags), so they cannot be moved.

IMPORTANT caveat for all "earlier seasons": evaluating a model fitted on 2006+ data on 2002-05 is a **backward-in-time** test. It checks
robustness of a frozen specification (hyperparameters, features) in an older era with the same rating warm-up procedure applied inside the window.
It is NOT a prospective test, rules/style drift is large (three-point era, pitch clock, NFL rule changes), and any model that learns
parameters from later data must be refitted only on data inside the holdout window's past. Treat as "out-of-era replication", never as validation.

## Seasons used so far (from the pre-registrations and loaders)
| Sport | Warm-up | Train | Validation | Test (seen) |
|---|---|---|---|---|
| NBA team (Phase I/II) | 2004-05 | 2006-18 (Phase II from 2019) | 2019-22 (Phase II 2022-24) | 2023-27 (2027 to 2026-12-13) |
| NBA player/injury | 2015+ learners, injury 2018-19+ | 2020-21 / 2015-2022 | 2022-24 | 2023-27 |
| NCAAM | 2011-12 | 2013-19 | 2020-22 | 2023-27 |
| NFL games | - | 2006-17 | 2018-21 | 2022-26 |
| NFL players | - | 2013-17 | 2018-21 | 2022-26 |
| MLB | 2015 | 2016-21 | 2022-23 | 2024-26 |
| Tennis | 2000-04 | 2005-20 | 2021-23 | 2024-2026-12 |
| Replication labs | NBA/NFL/MLB seasons 2000-2026 for season-level questions (REP-E, e.g. Pythagorean on `gl2000-2025`) | | | |

## Per sport: seasons never used for modelling
| Sport | Never-used seasons | Source / licence | Availability and size | Status |
|---|---|---|---|---|
| NBA | 2001-02, 2002-03 (ESPN season labels 2002, 2003): 1,260 and 1,277 games with team box scores, 1,261/1,278 schedule rows | sportsdataverse-data releases (ESPN-derived), CC-BY-4.0 repository licence; underlying facts from ESPN | **Downloaded** to `data/raw/nba/espn_nba_team_boxscores/team_box_2002|2003.parquet` and `espn_nba_schedules/nba_schedule_2002|2003.parquet` (0.5 MB total). Player box scores and injury reports do not exist for this era (injury reports start 2018-19). Earlier than 2002 not in the release (not probed further). | Usable for team-level rating/win/margin/total only |
| NCAAM | 2004-05 to 2009-10 (4,366 / 4,923 / 5,244 / 5,405 / 5,639 / 5,748 games with box scores; 2003, 2004 releases are near empty: 1 and 12 games; 2002 is a 404) | same | **Downloaded** to `data/raw/ncaam/espn_mens_college_basketball_team_boxscores/team_box_2003..2010.parquet` (4.5 MB). Early seasons include non-D1 games and have sparser coverage (ESPN-derived, check completeness before use). | Usable team-level; 2005 is the first season with reasonable coverage; warm up on 2005-06 |
| NFL | 1999-2005 (1,845 games; scores and closing lines are already in `games.csv`, never modelled) | nflverse-data CC-BY-4.0 | Game results already held. **Not downloaded** (large): pbp 1999-2005 at ~13 MB per season (about 90 MB), player weekly stats ~0.7 MB per season (small, ~5 MB). HEAD checks returned 200 for 1999. | Team-game holdout available now; play/player level needs download of about 100 MB |
| MLB | 1990-1999 game logs (about 2,000-2,430 games per season; **downloaded**, 3.5 MB, `data/raw/mlb/holdout_gl_pre2000/`). 2000-2014 game logs were fetched in Phase I by the replication lab for season-level Pythagorean work (REP), so season aggregates were seen; game-level forecasting on 2000-2014 is unseen but not strictly clean. | Retrosheet free use (notice required in any publication) | PA-level csvs exist for 2010-2014 (about 10 MB per season, not fetched, large); no Statcast before 2015 | 1990-99 clean for game-level; 2000-14 usable with the stated caveat; no starter-level or park-weather features for those years without more downloads |
| Tennis | ATP and WTA tour main-draw matches 1991-1999 (ATP 3,334-3,938 and WTA 2,529-2,996 matches per year; downloaded, see below); the mirror reaches back to 1968. Serve statistics are present for most 1991+ ATP rows; WTA 1995 has none (so serve/return models cannot be tested on WTA before about 2000+). Other tours: Challenger/qualifying (`atp_matches_qual_chall_*`) and Futures (`atp_matches_futures_*`) 1990s-2026 exist (0.7 and 2.2 MB per year); never used by any lab. | Aneeshers mirror of Sackmann data, CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike) | **Downloaded** 1991-1999 ATP and WTA (18 files, about 12 MB in total). NOTE: the 1991-99 tennis files, NBA 2002-03 and NCAAM 2003-10 files sit in the loaders' own folders (`data/raw/tennis/mirror/`, `data/raw/nba/espn_nba_team_boxscores|espn_nba_schedules/`, `data/raw/ncaam/espn_mens_college_basketball_team_boxscores/`) because an early fetch ran before I switched to separate folders; they are immutable so cannot be moved. Loaders use explicit year ranges (grep found no glob), so models are unaffected. Existing labs read explicit years, but `labs/tennis/export.py:rows_in(pattern)` globs `mirror/*` for row counts only; a re-export of the catalogue would count them. Do not include 1991-1999 in training. | ATP/WTA 1991-99 usable; Challenger/Futures 2000-2026 unseen as a separate population |
| Other leagues in the same sources | NBA-adjacent: WNBA, women's college basketball (sportsdataverse espn_wnba_team_boxscores, espn_womens_college_basketball_team_boxscores; HEAD 200 for 2010; 0.06-0.2 MB per season). NHL box scores 404 in that release. Soccer: football-data.co.uk Premier League 2005+ already held and 2004-05 returns 200 (86 KB), other leagues also free (research use, no licence). | CC-BY-4.0 / football-data.co.uk free download | Not downloaded (outside the five requested sports; small) | Candidate for transfer tests, not clean holdouts of the same population |

## Duplicate-leak checks done
- NBA 2002-03, NCAAM 2005-10 and NFL 1999-2005 appear in no prereg, loader range or model code (grep of `labs/*/*.py` year ranges). The NFL games.csv has the 1999-2005 rows but loaders filter to 2006+.
- MLB `gl2000-2014` appear in `labs/replication/b/pythag.py` (season totals). Flagged above.
- Tennis 1991-99 and Challenger/Futures: no loader reads them.

## Recommendation
1. Treat the pre-window seasons as a **secondary, out-of-era** holdout used ONCE per frozen spec: NBA 2002-03, NCAAM 2005-10, NFL 1999-2005 (team level), MLB 1990-99, tennis ATP/WTA 1991-99 (and Challenger/Futures for a population-shift test). Rating warm-up uses the first season inside the window; hyperparameters are frozen from the current validation seasons. Expect era drift, so only compare a challenger with its baseline, both frozen and both run on the same window; never quote absolute log loss as evidence of skill.
2. The only clean test of a fitted model remains **prospective** (see `research/PROTOCOL_HOLDOUT.md`): there are no untouched recent seasons.
3. Player-level (minutes, props, QB, pitchers) holdouts do not exist in earlier eras from permitted sources, except NFL player stats 1999-2005 (small download, not done; request approval if the football workstream needs it) and NBA player boxscores before 2004 (not in the release).
4. Large items not fetched: NFL pbp 1999-2005 (~90 MB), Retrosheet PA csvs 2010-2014 (~50 MB). Both are licence-permitted; fetch only when a workstream asks.
