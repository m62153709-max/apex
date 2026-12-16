# NBA zero-cost live data layer (2026-12-16)

Scope: make NBA forecasting run with ESPN paused, at zero cost, no account, models unchanged. Not legal advice; terms readings are in `nba_data_access.md`.
Nothing here contacts an ESPN host (the `apex.data.fetch` policy guard also refuses them; tested). `labs/basketball/prospective.py`, `apex/daily.py` and the ledger are untouched.

## 1. Why the plugin yielded nothing, and what was actually missing
`prospective.forecasts()` starts with `D.refresh_scoreboards()`, an ESPN fetch, so the child raised `SourcePaused` before any model ran. Everything else in the
production path is ESPN-free except `D.players()`, which fetches ESPN summaries for recent finals that are not cached (cache-only in the live layer).
Finding: the **schedule is not missing**. The release schedule on disk already lists the whole 2026-27 season with ESPN game ids and tip times (917 unfinished games;
Dec 16-23 verified), so event ids stay identical to the existing ledger (`nba-<espn id>`). What is missing is **results** after the last ESPN-cached game.

## 2. Sources, verified on disk today
| Need | Source | Evidence | Limit |
|---|---|---|---|
| Schedule, tip, ids | release schedule files (cached) | 11 games on Dec 14 completed, Dec 15 (2 games) and Dec 16 (13) scheduled; all Dec 16 tips equal the lineups' `gameStatusText` ET times (26 of 26 games matched, 0 tip mismatches) | postponements only caught on days with a lineups file |
| Day-of check | NBA `daily_lineups` JSON (archived by `labs/intelligence/prospective.py`, which fetches today and tomorrow) | schema: `games[].gameId` (NBA id, e.g. `0022600368`), `gameStatus` (1 scheduled, 2 live, 3 final), `gameStatusText` (tip time in ET while scheduled, then clock/Final), `homeTeam/awayTeam.teamAbbreviation`, `teamId`, `players[]` (`personId`, `lineupStatus` Expected/Confirmed, `position`, `rosterStatus` Active/Inactive, `timestamp` ET) | **Future days: only today and tomorrow are requested; tomorrow's file was never present in the archive (the 12-14 folder has no 12-15 file), so assume the file appears on the morning of the game day.** No tip date field (date comes from the file name). Game ids are NBA ids, not ESPN ids: mapped by (ET date, home, away) with `GS->GSW, NO->NOP, NY->NYK, SA->SAS, UTAH->UTA, WSH->WAS` |
| Injury listings | official PDF (phase2 parser, unchanged) | PDFs list matchups per game date, usable as a second schedule view but only for games with an injury row | stats only for games on a report day |
| Scores | TheSportsDB (free key) | cached parity earlier: 18 of 45 games, 0 mismatches | max 3 events/day, UTC dates, `<=3` requests per run, dev/testing-tier terms (ambiguous) |
| Player box | none free and cleared | | |

## 3. Design (`labs/basketball/phase4/live.py`)
- `games()`, `players(g)`, `injuries(g)`: same frames as `phase2.data`, without the ESPN calls; `players()` runs with a cache-only summary reader.
- `lineup_games()`, `schedule_check()`: latest snapshot per lineups day, tip parsing, ET-date~ matching, NBA-to-ESPN id map, tip mismatches, schedule-only and lineup-only games.
- `tsdb_scores()`: reuses a snapshot younger than 3 h, else at most 3 requests per run, records `fetched/cache/failed/skipped` per day.
- `staleness()`: results-through date, games past tip with no result (missing), per-team missing counts, TheSportsDB coverage of those games.
- `freshness_report()` / `completeness_text()` / `log_coverage()`: the data-completeness record used by the plugin and appended to `data/processed/basketball_p4/live_coverage.jsonl`.
- `annotate()`: every forecast gets the limitation *"completed results in the model frame run through <date>; features for games after that date are stale"* (+ counts), a `data_completeness` suffix, and `factors.data_staleness` (home/away results missing) so scoring can stratify stale from fresh.
- `build()` raises `LiveLayerTooStale` once results are older than 10 days: forecasting does not silently decay.
- Deliberate non-use: TheSportsDB scores are **not injected** into the model frame. They are partial (about 40%, source-chosen games), carry no box fields (possessions, shooting) the audited features consume, and would make Elo/form features depend on which games happened to be listed. Rest/back-to-back features are schedule-based and stay current; strength/form/player-rolling features are what go stale.

## 4. Plugin proposal (`labs/basketball/prospective_live.py`)
Same contract. `forecasts()` = `LV.build` then `FG.nba`, `FP.nba`, the unchanged audited `_shadow_player_records` (nba-v3.0-pplay-shadow), then `LV.annotate`. NCAAM is not produced (paused by `ops/focus.json`, ESPN-dependent).
`outcomes()` returns `[]` unless `BALLDONTLIE_API_KEY` and `BALLDONTLIE_STATS=1` are both set (paid tier), and then leaves unmatched players pending rather than scoring them as not played. `game_outcomes(ids)` offers TheSportsDB final scores for the core reconciler. `--dry-run` runs a child process like `apex.daily.run_plugin`, checks `apex.ledger.REQUIRED` and verifies the ledger files' size/mtime are unchanged; no ledger function is imported or called.
**Dry run, 2026-12-16 16:40Z (child process, heavy-job slot, n_jobs=1 default):** 428 records = 28 game (nba-v2.1) + 200 player (nba-v2.1) + 200 player (nba-v3.0-pplay-shadow) for tips 2026-12-17T00:00Z to 2026-12-19T01:00Z; 0 records missing `ledger.REQUIRED` fields; 0 records without the staleness statement; ledger files byte/mtime unchanged. Staleness at the run: results through 2026-12-15T03:00Z (1.57 days), 2 games with no result in the frame (CLE-SA, POR-DEN; teams CLE, SA, POR, DEN), TheSportsDB had final scores for both (1 request). Lineups matched the schedule on 26 of 26 games over the 3 cached days (0 tip mismatches, 0 lineup-only, 0 schedule-only); no future lineups day was available; injury PDF 2026-12-16T16:30Z. Runtime about 20 minutes (the model fits, as in production).

## 5. Outcome reconciliation at zero cost
| Outcome | Scoreable? | How / why not |
|---|---|---|
| Game final scores (p_home, margin, total) | **Partially** (~40% of games, not random) | TheSportsDB via `reconcile_live.scores_from_tsdb`; tag `partial_source`; report as subset, never as league performance. Complete with a free balldontlie key (`scores_from_balldontlie`, games endpoint). |
| Player pts/reb/ast/3PA/3PM/min/PRA | **No** | needs box scores (balldontlie ALL-STAR $9.99/mo, or equivalent). |
| Player `p_play` | **No (honestly)** | The next-day injury report lists *pre-game* designations, not who played: "Out" is a forecast input, so scoring against it is circular; absence from the report says nothing. Lineups JSON captured after a game gives one-sided labels: `rosterStatus=Inactive` = did not play (certain), confirmed starter = probably played; dressed non-starters are unknown (coach's-decision DNPs are common). Labelling only the extremes makes log loss optimistic by construction. `participation_labels()` provides them as a **diagnostic only** (e.g. check p_play for inactives is near 0); they must not be written as ledger outcomes. Post-game snapshots exist only when a cycle runs after the final (one example: 2026-12-15 03:12Z, 388 players over 11 games). |

## 6. balldontlie client (`sources/balldontlie.py`), inactive
Key only from `BALLDONTLIE_API_KEY`; no key means `NoApiKey` before any HTTP call; key sent only in the Authorization header, absent from repr/errors/raw filenames (tested); 12.5 s minimum spacing (5/min) and `Retry-After` handling; cursor pagination; host policy check; raw responses saved dated and immutable with a manifest line. Free: `games()`, `players()`, `teams()`. `stats()` additionally needs `enable_stats=True` or `BALLDONTLIE_STATS=1`. Response field names follow the public docs from memory and are **unverified** against a live response: check on the first keyed call. No account was created.

## 7. Tests
`tests/test_nba_live_layer.py` (14, no network): tip parsing, staleness statement, TheSportsDB coverage, schedule/tip-mismatch check, annotation on every record, ledger write functions never referenced, ESPN policy guard, one-sided participation labels, balldontlie no-key/no-call, key hygiene, 5/min spacing and 429 backoff, stats flag, parsers.

## 8. Gaps and what would close them
| Gap | Closure | Authorisation needed |
|---|---|---|
| Results since 2026-12-15 (all new finals) | free balldontlie account (games: complete scores) | create one free account, key in the git-ignored env, 5 req/min |
| Player box scores, minutes (all player outcomes, minutes model refresh) | balldontlie ALL-STAR $9.99/mo (stats endpoint, unverified fields) | up to $10 for one month |
| Confirmed starters/lineups history, PBP | GOAT $39.99/mo | up to $40 one month |
| Terms of the stats.nba.com static lineups file, TheSportsDB dev tier | read and confirm | founder confirmation |
| The 2027-01-15 data gate | not met at zero cost: no cleared source feeds player outcome reconciliation |  |
