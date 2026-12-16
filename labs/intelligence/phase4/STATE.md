# Phase IV data-source workstream state (2026-12-16)
Goal: permitted free replacements for paused ESPN feeds. Full write-up and integration proposal: `research/reports/phase4_data_sources.md`.
Built (all fetches via apex.data.fetch, new dated names under data/raw/<sport>/p4/, manifests appended):
- labs/football/phase4/sources/nflverse.py  (games, injuries, depth, rosters; fetched 2026-12-16)
- labs/basketball/phase4/sources/thesportsdb.py + replay_results.py (NBA results, free key, 3 events/day cap, 429 under load)
- labs/basketball/phase4/sources/nba_injury_pdf.py (wraps phase2 PDF parser; parity vs sportsdataverse injury archive)
- labs/intelligence/phase4/sources/open_meteo_forecast.py (fixed-lead weather forecast archive; index data/processed/intelligence_p4/wx_forecast_archive.jsonl; 24 rows archived, 21 requests)
- labs/tennis/phase4/sources/tml_results.py (results only; no real parity window yet)
- tests/test_phase4_sources.py (9 pass; full suite 114 pass)
Resume: `uv run pytest tests/test_phase4_sources.py`; weather archive: `uv run python -m labs.intelligence.phase4.sources.open_meteo_forecast`
(re-run every ~3 h; archives each game once per fixed lead bucket via only_due=True from code). Do not re-hit TheSportsDB until the 429 clears.
Blocked: NBA cdn.nba.com 403 (not retried); NCAAM no cleared source; tennis fixtures none; lineups none; sportsdataverse treated as not cleared.
Not touched: labs/*/prospective.py, apex/daily.py, ledger. No Monid, X, paid services; no espn host contacted.

## NBA data-access audit (2026-12-16)
Report: research/reports/nba_data_access.md. New: labs/basketball/phase4/sources/nba_lineups.py (parses cached daily_lineups JSON, no network; test in tests/test_phase4_sources.py, 10 pass).
Finding: labs/intelligence/prospective.py already collects stats.nba.com/js/data/leaders/00_daily_lineups_*.json (200, lineupStatus + timestamps): flagged as same-terms AMBIG, founder to confirm.
Not fetched: stats.nba.com APIs, nba_api, Basketball-Reference, Kaggle, balldontlie (key), paid vendors, sportsdataverse, shufinskiy/nba_data. No spending.
