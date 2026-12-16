# Strategic pivot: single-sport specialization (decided 2026-12-16)

**Primary sport: NBA, subject to a data gate. Fallback: NFL.** Evidence: `research/SPORT_SELECTION.md`, `research/reports/nba_data_access.md`, `research/reports/phase4_data_sources.md`.

Why NBA: the only sport with a large, prospectively resolvable effect (participation given the official injury report: own report status +0.143 log loss, BB-E59, seen seasons, independently audited Replicated (AUDIT_PHASE4_NBA_PLAYER; own status is ~94-95% of recoverable information);
role history +0.0049), about 49 games/week, daily information flow, and athlete-level information that matters. NFL is fully cleared for data (nflverse, Open-Meteo) but its audited
headroom is thin and it is dormant after early February.

Data gate (no money spent): NBA new-game outcomes (final scores, player box scores/minutes) have no cleared free source after the ESPN pause. Free and cleared now: NBA injury report PDFs,
expected lineups archive, partial scores (TheSportsDB, 3 events/day). **Deadline 2027-01-15**: if no cleared, authorised outcome source is feeding reconciliation, NFL becomes primary.
Founder authorisations that would close the gap (none given): a free balldontlie account (games/players), up to ~$10 for one month of its paid tier with player game stats, or up to ~$40 for
box scores, lineups and play-by-play (`research/reports/nba_data_access.md` section 5).

Consolidation (nothing deleted): `ops/focus.json` pauses the tennis lab and the NCAAM plugin part (and shadow ncaam-v3.0-kf); football runs passively as the fallback; research agents are assigned to
NBA components only. Allocation target: 35% data/information, 30% NBA modelling, 20% independent validation, 10% simulation, 5% software.
Expansion to another sport only after NBA has reliable pipelines, strong models and sufficient prospective evidence.
