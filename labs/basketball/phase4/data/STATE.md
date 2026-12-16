# NBA live data layer: state (2026-12-16)

Code: `labs/basketball/phase4/live.py` (frames + staleness/freshness), `labs/basketball/prospective_live.py` (proposed drop-in plugin, NOT wired),
`labs/basketball/phase4/reconcile_live.py`, `labs/basketball/phase4/sources/balldontlie.py` (inactive). Tests: `tests/test_nba_live_layer.py` (no network).
Full write-up: `research/reports/nba_live_layer.md`. ESPN hosts are never contacted by any of this code.

| Need | Zero-cost source in use | Status |
|---|---|---|
| Schedule, tip times, ESPN game ids | release schedule files on disk (full 2026-27 season, ESPN ids) | current; tips cross-checked to daily_lineups for days archived |
| Day-of tip confirmation, expected/confirmed lineups, inactives | stats.nba.com daily_lineups JSON, archived by labs/intelligence/prospective.py (cache read only) | today and, when published, tomorrow; no day beyond tomorrow ever observed |
| Completed results in the model frame | cached history | through 2026-12-15 03:00Z (last ESPN-cached game, 2026-12-14 ET). STALE since |
| New final scores | TheSportsDB free key | partial (max 3 events/day), recorded, NOT fed to the model frame |
| Player box scores / minutes | none | missing (cached history only) |
| Injuries | sportsdataverse archive + NBA official PDF | current to the latest PDF; archive snapshot 2026-12-14 |

Every forecast record carries: "completed results in the model frame run through <date>; features for games after that date are stale",
plus `factors.data_staleness` (per-team missing results) and a data_completeness suffix. The layer raises `LiveLayerTooStale` after 10 days stale.
Daily coverage records: `data/processed/basketball_p4/live_coverage.jsonl` (append-only).

Not scoreable at zero cost: all player stat outcomes; p_play (no source says who played; lineups give one-sided labels only: inactive = did not play,
starter = probably played; diagnostics, not ledger outcomes). Scoreable partially: team final scores for the ~40% TheSportsDB lists.
To activate balldontlie: founder authorises a free account; set BALLDONTLIE_API_KEY in the git-ignored env file (stats additionally BALLDONTLIE_STATS=1 on a paid tier).
