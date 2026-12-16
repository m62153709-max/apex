# Phase IV: ESPN-free data sources (2026-12-16)

Good-faith reading of public terms by a research agent, **not legal advice**. ESPN hosts are paused (`ops/source_policy.json`); none was contacted.
Classes: OK = fine for private non-commercial research; AMBIG = unclear, private use only, never publish raw; NO = not cleared / blocked.
"Publish" = what may appear in the repo or terminal: aggregates with attribution unless noted; raw and player-level tables never.

## 1. Source table
| Need | Candidate | What I read / tried | Private research | Publish | Built |
|---|---|---|---|---|---|
| NFL schedule/results | nflverse-data `schedules/games.csv` | repo labelled CC-BY-4.0 (label only, text not shown); upstream NFL terms not stated | OK | aggregates + attribution "nflverse (CC BY 4.0)" | `labs/football/phase4/sources/nflverse.py` |
| NFL injuries, depth charts, rosters, PBP, snaps | nflverse releases (`injuries`, `depth_charts`, `rosters`) | same; injuries are weekly (no publish time; practice + game status); depth chart rows carry `dt` | OK | aggregates only | same module |
| Weather forecasts with issue time | Open-Meteo forecast / previous-runs / historical-forecast / archive | terms read: free API non-commercial only, <10,000 calls/day, CC BY 4.0; storing not addressed; `api.open-meteo.com/robots.txt` is `Disallow: /` (API host, documented programmatic use) | OK | aggregates + "Weather data by Open-Meteo.com (CC BY 4.0)" | `labs/intelligence/phase4/sources/open_meteo_forecast.py` (forecast run; archive and previous-runs URL builders, not yet called) |
| Official NBA injury reports (timestamped) | ak-static.cms.nba.com PDFs | nba.com/termsofuse s.9 re-read: private non-commercial OK, attribute NBA.com, no gambling use, no "database of regularly updated statistics" without consent; no bot clause | AMBIG-leaning-OK | NO raw/player-level | `labs/basketball/phase4/sources/nba_injury_pdf.py` (wraps phase2 parser) |
| NBA schedule + final scores | TheSportsDB free key `123` | docs_terms_of_use.php read: official endpoints may be copied and stored locally; free tier "for developing and testing"; no site scraping; attribution welcome. Free key returns at most 3 events/day and answered 429 after about 15 requests in a few minutes | AMBIG, **coverage ~40%** | AMBIG | `labs/basketball/phase4/sources/thesportsdb.py` |
| NBA schedule/box/PBP/lineups | cdn.nba.com liveData and static JSON | One request each to `scheduleLeagueV2_1.json` and `todaysScoreboard_00.json`: HTTP 403 Access Denied (Akamai) with our honest UA. robots.txt also denied. | **NO (closed door; not retried, no UA change)** | NO | none |
| NBA lineups (expected/confirmed) | stats.nba.com | earlier 404, left alone | NO | NO | none |
| NBA/NCAAM box scores, PBP, shots | sportsdataverse-data / hoopR / wehoop | ESPN-derived (scraped from ESPN APIs). A CC BY 4.0 label on the mirror cannot grant rights ESPN's Disney terms withhold; terms licence text not readable by our tool. No automated request to ESPN is made by downloading from GitHub, but the content inherits the concern. | **NOT cleared (default)**; existing on-disk copies stay as history | NO | none (nothing new fetched) |
| NCAAM schedule/scores | ncaa.com / third-party ncaa-api (henrygd) | ncaa.com terms page returned empty to our tool; robots.txt readable and generic. The ncaa-api host is an unofficial scraper of ncaa.com (one probe returned 200, not used further). Sports-Reference, KenPom: terms bar bots (not re-read today) | **NO / unresolved** | NO | none |
| Tennis results | TennisMyLife season CSVs (stats.tennismylife.org) | terms as in DATA_SOURCES.md (personal/educational/non-commercial; no CSV redistribution); robots.txt allows `/` | OK | aggregates only | `labs/tennis/phase4/sources/tml_results.py` |
| Tennis fixtures/draws | ATP/WTA/ITF sites | prohibit scraping (not re-read); ESPN paused | **NO** | NO | none |
| Team announcements / confirmed starters | official team RSS/sites | terms unread per team | unresolved | NO | none |
| Bluesky official-account feeds | public AppView (earlier plan) | open API; accounts unverified | OK-to-probe | text not published | not built here |

## 2. Parity results (replacement vs cached ESPN-derived data on disk; join on teams + date)
- NBA results, TheSportsDB vs ESPN scoreboards, UTC 12-05..12-14: 18 TSDB games, 18 joined, 0 score mismatches, 0 completed-flag mismatches, start times identical, 0 TSDB-only games. ESPN had 45 games in the window, so TSDB free coverage is 40% (cap of 3 events/day). **Accurate but insufficient.**
- NBA injury PDF parser vs sportsdataverse archive of the same official reports, 5 shared report times: 408 vs 408 rows, 402 joined, 0 status mismatches (6 rows differ in name formatting only).
- NFL games.csv vs ESPN NFL scoreboards (12-13/14): 31 of 31 joined, 13 both final, 0 score mismatches; nflverse had 2 finals ESPN's earlier snapshot did not yet show.
- NFL nflverse week-14 injury report vs ESPN injury feed (12-14): 265 players joined by name; of 122 nflverse Out/Doubtful/Questionable, 81 are also ESPN-flagged and 116 appear in ESPN's listing. ESPN lists IR/long-term and is broader (800 rows vs 328); nflverse is the official game-week list. Replacement is adequate for the Friday-report use, not identical.
- Weather: same API, units and window formula as the existing `labs/intelligence/weather.py` (test asserts equality on a cached file); first run archived 24 games at 21 stadiums (one request per stadium).
- Tennis: **no overlap window exists** (ESPN tennis cache is only ITF Limoges, absent from TML; the tour is in its off-season). Parser and parity function are tested on synthetic data only. Real parity is deferred to January 2027.
Artifacts: `data/processed/{basketball_p4,football_p4}/*.json`; tests `tests/test_phase4_sources.py` (9 pass; full suite 114 pass).

## 3. What no cleared replacement exists for, and the cost
| ESPN feature | Status | Loss |
|---|---|---|
| NBA player box scores / minutes for new games (labs/basketball/phase2/data.py `summary_rows`) | none | Current-season minutes, usage and role features freeze at the last cached game; minutes/player-prop models and EB workload features stop updating. History stays usable. |
| NCAAM schedule, scores, player data | none | NCAAM forecasts and reconciliation stop; no player-level NCAAM data at all. |
| NBA schedule/outcomes (apex/reconcile.py, scoreboards) | partial (TSDB <=3 games/day) | About 40% of games can be reconciled; the rest stay pending. Not enough to score the NBA ledger honestly. |
| Tennis fixtures (prospective.schedule) | none | No new pre-match forecasts. Results (day-lagged, tour-level only) come from TML. |
| Confirmed starting lineups, NBA PBP/shots | none | The lineup-confirmation family of INT-E10 cannot be evaluated; shot/PBP features stop for NBA. NFL PBP is unaffected (nflverse). |
| ESPN NFL news/transactions | none | Transactions/news signals gone; nflverse injuries/depth/rosters cover availability. |

## 4. Unresolved permissions (honest list)
1. NBA.com: whether the injury PDFs count as "statistics"/"database"; written permission still not requested. cdn.nba.com returns 403, so no NBA schedule/box source is reachable without circumvention (not attempted).
2. TheSportsDB: free key is described for development and testing; research use is a reasonable reading, not confirmed. A Premium plan (paid) would lift the 3/day cap: **not purchased**.
3. sportsdataverse/hoopR/wehoop: ESPN-derived; unresolved, treated as not cleared. Founder decision needed on whether reading already-published GitHub releases is acceptable.
4. nflverse: licence text not displayed, upstream NFL terms unstated.
5. NCAA.com terms unreadable; ncaa-api is a third-party scraper.
6. Open-Meteo: storage of forecasts not addressed; API-host robots.txt is a blanket Disallow.
7. Team feeds, Bluesky account verification, ATP/WTA terms: unread/unverified.

## 5. Integration proposal (for the founder after auditor review; nothing below is applied)
- `apex/reconcile.py`, NFL block: unchanged (already nflverse). NBA/NCAAM block: replace the ESPN scoreboard loop with `labs.basketball.phase4.sources.thesportsdb.fetch_day(utc_date, "nba")` then `parse_day(path)`; join on `home`/`away` nickname + UTC date; NCAAM: no swap (leave pending). Budget 1 request per UTC date, pause 3 s, stop the run on first 429.
- `labs/basketball/prospective.py` / `phase2/data.py`: `refresh_scoreboards()` and `summary_rows()` have no replacement. Make `players()` skip the `recent` summary loop (release files only) and mark minutes features stale; keep `injuries(live=True)` (NBA PDF + sportsdataverse injury parquet, not ESPN).
- `labs/tennis/prospective.py`: `schedule()` no replacement (disable forecasts). `outcomes()`: swap the ESPN scoreboard block for `tml_results.collect(tour, year)` then `tml_results.results(path)`, match unordered player pair within the tournament week; results lag by days.
- `labs/intelligence/prospective.py` (NFL injuries/depth/transactions): replace ESPN calls with `labs.football.phase4.sources.nflverse.collect("injuries"|"depth"|"rosters", season)` then `injuries(path)`; use retrieved_at as information time. Drop ESPN news/transactions.
- `labs/intelligence/weather.py:main`: replace with `labs.intelligence.phase4.sources.open_meteo_forecast.run(nflverse.games(latest_games_csv), only_due=True)`; schedule it every 3 hours so each game is caught inside each fixed-lead tolerance window (120/72/48/24/12/6/3 h). Evaluate against `observed_url` (archive API) after kickoff.
