# Data sources, licences and what this repository publishes

APEX is a non-commercial research project. It places no wagers and gives no betting advice. This file is a good-faith reading of
public terms by the project's authors; it is **not legal advice**. Terms were re-read on 2026-12-15 where reachable and can change.
If a status below is "unclear", the data is **not** included in this repository and you should fetch it yourself under the source's own terms.

## What is and is not in this repository
| Published | Not published |
|---|---|
| Source code, protocols, pre-registrations, reports, hypotheses, literature notes | Raw data (`data/raw/`) and processed datasets (`data/processed/`) of any source |
| Per-experiment metrics and audit JSON (`research/experiments`, `research/audits`) | Per-event forecast ledger (`artifacts/ledger/`) and saved predictions (`artifacts/predictions/`) |
| Aggregate leaderboard and prospective summary statistics (counts, scores, calibration; no per-game or per-player forecast rows) | Per-player rating tables and player-level stat forecasts (stripped from `artifacts/export/sports/*.json`) |
| Download manifests: URL, SHA-256, size, licence string, timestamp (`data/manifests/*.jsonl`) | Daily scheduler logs, Monid outputs, anything collected from X or other social media, the news/injury "intelligence feed" items |
| Model-selection results as numbers (Brier, log loss, CRPS, MAE, ...) | Trained model files and caches |

Reason for the conservative cut: NBA.com bars use of its statistics "in connection with any gambling activity", and per-event or per-player forecasts can
be misread as betting tips. Aggregate metrics cannot.

## Paused sources
Automated access to the hosts listed in `ops/source_policy.json` is paused. `apex.data.fetch` raises `SourcePaused` for them, already cached
files stay readable, and `apex.daily` reports the affected plugin as `paused` rather than failed. A host is removed only on explicit maintainer approval.

| Host | Status | Reason |
|---|---|---|
| espn.com, espncdn.com (including `site.api.espn.com`) | **Paused** (policy file; initially dated 2026-12-16) | ESPN terms read as prohibiting automated extraction (see the ESPN row below and "Open questions"). |

Effect: NBA, NCAAM and tennis forecasting and reconciliation that relied on ESPN scoreboards are effectively stopped until cleared replacements exist.
Data derived from ESPN that is mirrored elsewhere (sportsdataverse, hoopR, wehoop) is treated as **not cleared by default**; copies already on disk stay as history.
The rows below that mention ESPN describe past collection.

## ESPN-free replacements (Phase IV review)
Source: `research/reports/phase4_data_sources.md`, a good-faith reading of public terms, **not legal advice**. Nothing was fetched from ESPN hosts.
OK = fine for private non-commercial research; AMBIG = unclear, private use only, never publish raw; NO = not cleared or blocked. "Publish" rules stay conservative: aggregates with attribution at most; raw and player-level tables never.

| Need | Candidate | Status | Publish | Collector |
|---|---|---|---|---|
| NFL schedule/results | nflverse-data `games.csv` (labelled CC-BY-4.0; upstream NFL terms not stated) | OK | aggregates + "nflverse (CC BY 4.0)" | `labs/football/phase4/sources/nflverse.py` |
| NFL injuries, depth charts, rosters | nflverse releases (same caveat) | OK | aggregates only | same module |
| Weather forecasts with issue time | Open-Meteo forecast API (non-commercial, under 10,000 calls/day, CC BY 4.0; storage not addressed; API-host robots.txt is `Disallow: /`) | OK | aggregates + "Weather data by Open-Meteo.com (CC BY 4.0)" | `labs/intelligence/phase4/sources/open_meteo_forecast.py`, `ops/weather_archive.py` |
| NBA injury reports (timestamped) | ak-static.cms.nba.com PDFs (NBA.com terms s.9; see NBA.com row) | AMBIG, leaning OK | **No** raw or player-level | `labs/basketball/phase4/sources/nba_injury_pdf.py` |
| NBA schedule and final scores | TheSportsDB free key (free tier "for developing and testing"; 3 events/day cap, 429 after about 15 requests) | AMBIG; coverage about 40% of games | AMBIG | `labs/basketball/phase4/sources/thesportsdb.py` |
| Tennis results | TennisMyLife season CSVs (non-commercial; no CSV redistribution) | OK | aggregates only | `labs/tennis/phase4/sources/tml_results.py` |
| NBA schedule, box scores, play-by-play | cdn.nba.com | **NO**: HTTP 403 with our honest User-Agent; not retried, no workaround | NO | none |
| NBA lineups | stats.nba.com | **NO** (earlier 404, left alone) | NO | none |
| NBA/NCAAM box scores, play-by-play, shots | sportsdataverse-data / hoopR / wehoop (ESPN-derived) | **NOT cleared** by default | NO | none |
| NCAAM schedule and scores | ncaa.com / third-party ncaa-api (unofficial scraper); Sports-Reference and KenPom terms bar bots | **NO / unresolved** | NO | none |
| Tennis fixtures and draws | ATP/WTA/ITF sites (prohibit scraping) | **NO** | NO | none |
| Team announcements, confirmed starters | official team sites/RSS (terms unread) | unresolved | NO | none |

Tennis parity against the replacement could not be tested (no overlap window); the parser is tested on synthetic data only. Unresolved permissions are listed in section 4 of the report.

## NBA data-access findings (research report of 2026-12-16)
Source: `research/reports/nba_data_access.md`, a good-faith reading of public terms and pricing pages, **not legal advice**. No account was created, no key requested, nothing bought, and no data endpoint was called for this review. Prices and plan contents are public list prices **as of 2026-12-16 and may have changed: verify before relying on any of them.** Nothing here is a recommendation to buy a product or to use data for any wagering purpose; this project does neither. Classes: **cleared** (fine for private non-commercial research), **ambiguous** (private use only, never publish raw), **not cleared** (blocked or inherits terms that bar use).

| Need | Source | Class | Note |
|---|---|---|---|
| Timestamped injury reports | official NBA injury-report PDFs (ak-static.cms.nba.com) | ambiguous, leaning cleared for private research | NBA.com terms s.9; no bot clause; never publish raw or player-level tables; aggregates with attribution |
| Expected and confirmed lineups | daily lineups JSON already archived by the intelligence lab (stats.nba.com host) | ambiguous, flagged | same terms as above; maintainer should confirm; same publish rule |
| Partial schedule and final scores | TheSportsDB free key | ambiguous; about 40% of games (3 events a day); "development and testing" tier | scores matched on every overlapping game; not used as model input |
| Schedule and final scores (complete) | balldontlie free tier (games, players; 5 requests a minute) | cleared by its terms, but needs an account and key, **not created** | would close the schedule and scores gap |
| Player box scores, injuries | balldontlie paid tiers (about $9.99 a month: game player stats and injuries; about $39.99 a month: box scores, lineups from 2025-26, play-by-play) | terms permit personal or commercial use, redistribution except as a competing data API | **not purchased**; contents and injury timestamps unverified until a key exists |
| Box-score and play-by-play history | BigDataBall (roughly $20 to $80 depending on product and season) | terms not read | **not purchased**; verify terms first |
| Other providers (SportsDataIO personal tier, Sportradar trial, api-sports.io) | quote or unclear | not cleared for this use or terms unread | not used |
| NBA schedule, scoreboard and play-by-play JSON (cdn.nba.com) | | **not cleared**: HTTP 403, no workaround attempted | |
| stats.nba.com API endpoints and `nba_api`, and play-by-play mirrors scraped from them | | **not cleared** (ambiguous leaning no; the client library grants no data rights) | |
| ESPN-derived box scores and play-by-play (sportsdataverse, hoopR) | | **not cleared** by default (inherits ESPN terms); copies already on disk stay as history | |
| Basketball-Reference / Sports-Reference, Kaggle NBA datasets | | **not cleared** (terms bar scraping; dataset licences vary and upstream terms apply) | |

What this means: at zero cost the project has injury reports, lineups and partial scores, but **no cleared, authorised source of new-game player box scores**, so player minutes and statistics cannot be reconciled for new games. A free account on a provider whose terms permit research would close the schedule and score gap; player box scores need a paid tier. Which, if any, to adopt is the maintainer's decision (see the data gate in [docs/STRATEGY.md](docs/STRATEGY.md)). NBA.com's terms also restrict gambling-related use of its statistics, so only aggregate metrics are published, and a reseller does not remove upstream NBA content restrictions (not legal advice).

## Per-source review
"Acquire" lists the command that fetches the source with provenance recording (`apex.data.fetch`, honest User-Agent `apex-research/0.1`, caching, SHA-256 in `data/manifests/`).

| Source | What the terms say (read 2026-12-15 unless stated) | What APEX does | Raw data | Derived datasets | Models / forecasts | Aggregate results / screenshots | Acquire it yourself |
|---|---|---|---|---|---|---|---|
| **NBA.com** (official injury report PDFs at ak-static.cms.nba.com; daily lineups at stats.nba.com) | nba.com/termsofuse s.9: NBA statistics only for "legitimate news reporting or private, non-commercial purposes", "prominent attribution to NBA.com", not "in connection with any gambling activity (including legal gambling activity)", not with fantasy or commercial products, not in a product featuring "a database ... of comprehensive, regularly updated statistics" without consent. s.1: no distribution/republication for public or commercial purposes without written permission. No explicit bot/scraping clause. s.14 lets the NBA restrict access. | Archives the injury report PDF about 6 times a day, parses statuses; lineups endpoint returned 404 and was left alone. Used only for private research features. | **No** | **No** (player-level) | **No** per-player or per-event | Yes, aggregate only, attribute NBA.com, never combined with betting lines | `uv run python -m labs.basketball.refresh`, `labs.intelligence.prospective` |
| **ESPN** site.api.espn.com JSON (scoreboards, summaries, schedules) | The JSON API has no public terms. Disney Terms of Use: personal, non-commercial use; prohibit robots, scripts or other automated means to access or extract data, and use for building AI tools. `www.espn.com/robots.txt` disallows named AI crawlers; `site.api.espn.com/robots.txt` was unreadable (HTTP 403). | About 595 snapshot files (schedules, scores, outcome resolution, NFL injuries) at low frequency. | **No** | **No** | No per-event | Aggregate metrics only | `labs.basketball.refresh`, `labs.intelligence.prospective`. **Unclear / leaning outside the terms**; the project recommends pausing the NFL injury/depth/transaction collectors. If you can, prefer the sportsdataverse and nflverse mirrors. |
| **sportsdataverse-data** (GitHub releases: ESPN-derived NBA/NCAAM box scores, schedules, play-by-play, NBA injury reports; MLB Statcast and parks) | Repository shows "CC-BY-4.0 license"; the licence text and its DATA-USE.md could not be read by our tool. Upstream terms of ESPN / NBA / MLBAM still apply to the facts. | Primary history for NBA and NCAAM; Statcast batted balls. | **No** (upstream terms uncertain) | **No** | Team-level aggregates only | Yes with attribution (CC BY 4.0: credit "SportsDataverse") | `uv run python -m labs.basketball.acquire`, `labs.basketball.phase3.ncaam.acquire`, `labs.baseball.download` |
| **nflverse-data** (schedules and results, play-by-play, player stats, injuries, snap counts) | Repository shows "CC-BY-4.0 license" (licence text not shown by the page; attribution required). Upstream NFL terms are not stated: unverified. The `games.csv` closing-line columns are betting market data. | Core NFL data. Closing moneyline used only as a labelled benchmark (REP-E05 replication, INT-E05), never as a model target or recommendation. | **No** | **No** | No per-game / per-player forecasts | Yes, aggregate, attribute nflverse (CC BY 4.0); benchmark-vs-market comparisons are aggregate calibration statistics only | Loaders fetch on demand: `uv run python -m labs.football.games` (via `apex.data.fetch`) |
| **TennisMyLife** (stats.tennismylife.org) | "Personal, educational and non-commercial research use only"; "not a commercial-use license"; "Redistribution or resale of the raw CSV files is not authorized"; permission needed for commercial use including "training or validating prediction models for commercial services" and "publishing model-generated probabilities on advertising-supported websites" or paid features; "Third-party rights and terms may also apply". | 74 files for tennis models and cross-checks. | **No** | **No** | Match-level probabilities not published | Aggregate metrics yes, non-commercial, name the source | `uv run python -m labs.tennis.download` |
| **Jeff Sackmann / Tennis Abstract** (tennis_atp, tennis_wta, Match Charting Project; used via the Aneeshers mirror) | CC BY-NC-SA 4.0: attribution, non-commercial, share-alike for adapted datasets. (Repository page could not be fetched in this review; licence string is taken from the file manifests.) Mirror is unofficial. | Match results, serve statistics, charted points. | **No** | **No** (share-alike would apply; not published) | Aggregates only | Yes, non-commercial, attribute "Jeff Sackmann / Tennis Abstract (CC BY-NC-SA 4.0)" | `labs.tennis.download` |
| **Retrosheet** (game logs, season CSVs) | Notice read at retrosheet.org/notice.txt: recipients may make any use, including commercial, if this statement appears prominently: "The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at www.retrosheet.org." No guarantee of accuracy. | MLB game and plate-appearance history 2015-2026 (plus 1990-2014 for replication/holdouts). | Not redistributed here (size, and simpler to fetch) | No | Aggregates | **Yes**, with the notice | `uv run python -m labs.baseball.download`, `labs.replication.b.download` |
| **MLB Stats API / Statcast / Baseball Savant** (statsapi.mlb.com schedules, Statcast via sportsdataverse) | gdx.mlb.com/components/copyright.txt: content is proprietary to MLB Advanced Media; "Only individual, non-commercial, non-bulk use ... is permitted"; other use needs prior written authorisation. The Baseball Savant site terms were not read. | Schedule and venue checks; Statcast batted balls (1.07 GB, via sportsdataverse). | **No** | **No** | Team-level aggregates only | Aggregate metrics, non-commercial | `labs.baseball.download`, `labs.baseball.phase2.download` |
| **Open-Meteo** (archive, previous-runs, forecast APIs) | open-meteo.com/en/terms: free API "only for non-commercial purposes" (private or non-profit use without subscriptions or ads; limits under 10,000 calls/day), data under CC BY 4.0. | About 1,500 calls: stadium weather for NFL and MLB. | **No** | **No** | Aggregates | Yes, attribute "Weather data by Open-Meteo.com (CC BY 4.0)" | `labs.baseball.download` (weather), `labs.intelligence.weather` |
| **Chadwick Bureau register** (player id crosswalk) | Open Data Commons Attribution License (from manifest; not re-read). | MLB id mapping. | No | No | - | Attribute Chadwick Baseball Bureau | `labs.baseball.download` |
| **football-data.co.uk** (soccer results with betting odds) | "intended for private individuals only, NOT commercial or data training products"; also rules out "automated bots/scrapers/AI". No formal licence. | Fetched once for a soccer side test; **not part of the five-sport programme.** | **No** | **No** | - | Not published; manifest `soccer.jsonl` excluded. **Recommendation: stop using it**, or ask permission. | not documented here |
| **Monid providers** (aggregator of scraping/search endpoints, accessed through the host MCP) | monid.ai/terms was not readable (404). Each provider has its own terms. Only $0 endpoints were ever run; no paid call. | Probes for news search (TinyFish) and an X search that returned nothing. | **No** | **No** | - | Not published (outputs). The inventory and design reports (`research/reports/monid_*.md`) contain prices and design notes only. | needs a Monid account; not required to reproduce any result |
| **X / social media** | x.com/tos and developer.x.com unreadable (HTTP 402). The director's rule is to refuse X data. | Nothing collected into the dataset. | **No** | **No** | - | **Nothing from X is published** | not supported |
| **Historical weather** (Open-Meteo reanalysis) | as Open-Meteo above; the reanalysis grid is not in-stadium observations | Joined to MLB/NFL games | No | No | - | Aggregates, with attribution | see Open-Meteo |
| **Betting-market benchmark lines** (nflverse `games.csv` closing lines; REP-E05 and INT-E05) | Market data embedded in nflverse schedules; upstream provider unstated, so treat as third-party data of unclear status. football-data odds columns fall under the football-data terms above. | Closing prices used only to compute a benchmark calibration score for a replication of published work; never a target, never a recommendation, never joined with NBA.com data. | **No** | **No** | No | Aggregate benchmark metrics only (published in `research/experiments`) | via nflverse loader |

## Reproducibility
- **Code and environment**: `uv sync` (locked by `uv.lock`; macOS needs `brew install libomp` for xgboost) then `uv run pytest`. Tests that need the private data skip with a clear reason.
- **Data**: nothing needed is shipped. Run the acquire command for a source, then the experiment's `run_command` in `EXPERIMENT_REGISTRY.md`. Every download is cached and recorded with URL and SHA-256 in `data/manifests/`; compare your hashes with the published manifests.
- **Upstream drift**: files can change or disappear (the Sackmann upstream repositories returned 404; the mirror is used). Exact numbers are guaranteed only from the cached copies of the original run; expect small differences otherwise.
- **Manifest note**: `apex.data.fetch` appends to `data/manifests/*.jsonl`. After cloning, your own fetches add lines to the published manifests; commit them separately or use a scratch checkout.
- **Prospective forecasts** (timestamped, hash-chained) cannot be reproduced after the fact; only aggregate statistics are published.

## Attribution (reproduce in any derived publication)
- NBA statistics: attribution to NBA.com.
- ESPN-derived data via SportsDataverse (CC BY 4.0); nflverse (CC BY 4.0).
- Tennis data: Jeff Sackmann / Tennis Abstract (CC BY-NC-SA 4.0); TennisMyLife (non-commercial research).
- "The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at www.retrosheet.org."
- Weather data by Open-Meteo.com (CC BY 4.0).
- MLB data: MLB Advanced Media, individual non-commercial use.

## Open questions for the maintainer (conservative defaults applied)
1. ESPN: terms read as prohibiting automated extraction; collection is now paused via `ops/source_policy.json` (see "Paused sources"). Open: whether already-published ESPN-derived mirrors (sportsdataverse) may be read at all.
2. Whether to ask NBA.com and TennisMyLife for written permission; until then derived player-level tables stay private.
3. football-data.co.uk: stop use (terms forbid bots and data-training products) or request permission.
4. nflverse / sportsdataverse licence texts and the upstream NFL/ESPN/NBA terms behind them were not fully readable; revisit if you add raw data later.
5. Whether the public web terminal (`web/`) is ever hosted publicly with ads or paid features; if so, TennisMyLife, Open-Meteo free tier and NBA.com terms all turn into "not allowed".
