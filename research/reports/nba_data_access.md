# NBA data access audit (2026-12-16)

Good-faith reading of public terms, **not legal advice**. Needs: (a) schedule+tip times, (b) final scores, (c) player box scores, (d) timestamped injury reports,
(e) confirmed starters/inactives near tip, (f) rosters/transactions, (g) play-by-play/shots, (h) history. ESPN hosts paused and never contacted.
No account created, no key requested, nothing bought. This session sent no request to any NBA host; accessibility evidence for NBA hosts is the earlier logged tests and the on-disk manifest.
Pages were read (terms/pricing) with a page reader only; no data endpoint was called.

## 1. Terms findings
- **NBA.com terms s.9 (re-read today)**: statistics only for "private, non-commercial purposes" or news with attribution to NBA.com; "may not be used in connection with any gambling activity"; not in "any website, product, or service that features a database" without express prior consent. s.1 bars republishing Basketball Content. No clause on bots, APIs, robots or stats.nba.com. Access method is unaddressed, so private research on NBA-published files is AMBIG-leaning-OK; anything feeding per-game/per-player forecasts that could be read as betting tips is the sensitive part (aggregate-only publication).
- **stats.nba.com / nba_api API endpoints**: unofficial, undocumented, same terms, historically IP-blocked; nba_api (MIT) is only a client and grants no data rights. Verdict: **ambiguous-leaning-no, not fetched**.
- **balldontlie**: ToS s.6 permits "any lawful personal or commercial purpose", including model training; redistribution allowed except as a competing data API; lawful gambling use permitted, no attribution needed; no scraping outside the API; keys not shareable. Friendliest terms found. Key requires account creation (not done).

## 2. Need x source table
| Need | Source | Tested result | Terms verdict | Lag | Cost | Publication licence |
|---|---|---|---|---|---|---|
| a schedule, tip times | cdn.nba.com scheduleLeagueV2_1.json | HTTP 403 (earlier, not retried) | blocked, no workaround | - | - | no |
| a schedule, tip times | TheSportsDB free key 123 | HTTP 200 earlier; 3 events/day; 429 after ~15 req | AMBIG (dev/testing tier) | same day | $0 | AMBIG, aggregate only |
| a/b schedule + scores | balldontlie free (games, players only) | not fetched: needs API key/account; 5 req/min | OK (permissive ToS) | near live | $0 | ToS allows; no attribution |
| b final scores | TheSportsDB | as above (18 of 45 games, 0 mismatches) | AMBIG | ~hours | $0 | AMBIG |
| c player box scores | balldontlie ALL-STAR "Game Player Stats" | not fetched: paid | OK | live | $9.99/mo | ToS allows |
| c box scores (team+player) | balldontlie GOAT; BigDataBall season/monthly; SportsDataIO; Sportradar | not fetched: paid | see section 4 | live to daily | $39.99/mo; $20-75 BDB | see section 4 |
| c/g box+PBP history | sportsdataverse / hoopR-nba-data (CC-BY-4.0 label, pushed 2026-12-16 per GitHub API 200) | metadata only; ESPN-derived | **not cleared** (inherits Disney terms) | ~daily | $0 | label only |
| g PBP + shots | shufinskiy/nba_data (Apache-2.0 repo; data scraped from stats.nba.com) | metadata API 200; data not downloaded | ambiguous-leaning-no (inherits stats.nba.com); also stale: README latest season 2024/25 | months | $0 | NO |
| g PBP | cdn.nba.com liveData | 403 | blocked | - | - | no |
| d injury reports | ak-static.cms.nba.com PDFs | 200, ~6 reports/day archived (latest cached 2026-12-15 12:00AM ET; 100s of files) | AMBIG-leaning-OK private | official publish time | $0 | no raw/player-level |
| d injuries | balldontlie ALL-STAR "Player Injuries" | not fetched: paid; docs do not show timestamp field | OK | unknown | $9.99/mo | ToS allows |
| e expected/confirmed lineups | stats.nba.com/js/data/leaders/00_daily_lineups_YYYYMMDD.json (static file, already collected by labs/intelligence/prospective.py) | **200 on 13 cached snapshots, latest 2026-12-16 16:00Z**; carries lineupStatus (Expected/Confirmed), per-player timestamp, rosterStatus | **AMBIG-leaning-OK, same s.9 as injury PDFs; flagged**: this is a stats.nba.com host. Not re-fetched by me; founder should confirm | minutes before tip (status turns Confirmed ~30 min pre-tip; today's 13 games all 'Expected' at 16:00Z) | $0 | no raw/player-level |
| e lineups paid | balldontlie GOAT (lineups from 2025-26), SportsDataIO Starting Lineups | not fetched: paid | OK / see 4 | live | $39.99/mo | |
| f rosters/transactions | balldontlie Players (free tier, key); NBA injury PDF + lineup rosterStatus; nba.com transactions page | not fetched | OK / AMBIG | daily | $0 | |
| h history | balldontlie (data "1946-current", box/plays start season unstated); BigDataBall $30-40/season; sportsdataverse (on disk, not new) | not fetched | | | | |
| any | Basketball-Reference / Sports-Reference | not fetched: terms prohibit scraping | NO | | | NO |
| any | Kaggle NBA datasets | not fetched: download needs login/API token; per-dataset licences vary and upstream is stats.nba.com/ESPN | NO | | | NO |
| any | api-sports.io (free 100 req/day, $15-35/mo) | one probe: HTTP 403 Forbidden to the page reader; not retried; key needed anyway | unresolved | | | |
| G League | gleague.nba.com (NBA terms), Sportradar G League | not fetched | NBA terms | | | |

## 3. Cleared pipeline today, ranked (zero cost)
1. Injuries (d): NBA official PDFs, `labs/basketball/phase4/sources/nba_injury_pdf.py` (parity 408=408 rows).
2. Lineups (e): existing archived daily_lineups JSON; new `nba_lineups.py` parses cached files (no network; test passes). Terms: flagged above.
3. Partial scores/schedule (a,b): TheSportsDB, ~40% coverage.
Rosters (f): derivable from lineups rosterStatus and injury report team lists; no transactions feed.
**Impossible at zero cost with a cleared source**: (c) player box scores, (g) play-by-play/shots for new games, (h) new-season history, complete (a)/(b). Free balldontlie covers (a)(b)(f) fully but only after a free account/key, which I did not create.

## 4. Paid options (nothing bought or signed)
| Provider | Price (public) | Provides | Terms for private research / gambling / redistribution |
|---|---|---|---|
| balldontlie | Free $0 (5/min: games, players); ALL-STAR $9.99/mo (60/min: + injuries, game player stats); GOAT $39.99/mo (600/min: + box scores, lineups from 2025-26, plays); All-Access $299.99/mo | live; history "1946-current" with per-endpoint starts not stated; injury timestamp field unverified | ToS read: personal or commercial use allowed, gambling lawful use allowed, redistribution allowed except competing API |
| BigDataBall | season pass $75 (team/player), $80 PBP; month $20-25; historical $30/season, PBP $40, schedule $10 | PBP with five-man lineups and shot coordinates; box scores; odds; no injuries; update lag unstated | Terms not read (page does not summarise); verify before use |
| SportsDataIO (Discovery Lab, personal non-commercial) | last season free; paid packages Fantasy/Odds, NBA price not shown (unverified third-party figures $5-75/mo) | box scores, Starting Lineups with confirmed flag, play-by-play, injuries; | personal non-commercial only; no raw-feed redistribution; research not addressed |
| SportsDataIO commercial | quote only | full | commercial licence, not for this use |
| Sportradar | 30-day trial, 1,000 req; NBA production quote only | everything, G League | trial is "internal testing" non-commercial; NBA addendum limits to editorial/non-commercial; enterprise pricing |
| NBA official/partner feeds (Genius, Sportradar) | quote only | official | enterprise, out of scope |
| api-sports.io | free 100/day; $15-35/mo | games/stats/injuries (unverified) | terms unread |

## 5. Cheapest paid closure per gap, and exact authorisation needed
- (a)(b)(f) complete schedule/scores/rosters: **$0** via balldontlie free key. Authorisation: "create one balldontlie free account with a project-neutral email chosen by me; store the key in the git-ignored env file; calls limited to 5/min."
- (c) player box scores + (d) cross-check injuries: **$9.99/mo** balldontlie ALL-STAR (Game Player Stats, Player Injuries). Minutes, points, rebounds, assists, 3PA/3PM are expected in Game Player Stats; unverified until a key exists. Authorisation: "spend up to $10/month for one month on balldontlie ALL-STAR, cancel after the audit, on my card."
- (e)(g) box scores/lineups/PBP: **$39.99/mo** balldontlie GOAT (plays; lineups start 2025-26). Authorisation: "spend up to $40 for one month on GOAT, one league (NBA), cancel after backfill."
- (g)(h) possession-level history: BigDataBall one-off, about $40 per season PBP (+$30 box): authorisation: "buy N named seasons, up to $X, personal-use licence confirmed after reading BDB terms."
Trial-month plan: ALL-STAR or GOAT for the shortest period, immediate backfill of the needed seasons, then cancel. ToS allows retained data after access ends.

## 6. Verdict
NBA specialisation is **feasible only with a small payment** (roughly $10-40 one month, or ongoing $10/mo). At zero cost we have injuries, lineups and partial scores but no new-game box scores or PBP, so player-minutes and possession models cannot be scored prospectively. Gambling-clause note: publish only aggregate metrics; balldontlie's ToS does not impose the NBA.com gambling restriction, but upstream NBA content restrictions are not removed by a reseller (not legal advice).
