# Lab state (2026-12-15, end of Phase III)
- 191 experiments scored. Phase III (71 audited): 0 Validated, 10 Replicated, 38 Inconclusive, 23 Rejected. Phase II: 22/28/8. Phase I: 11 "Validated" (retrospective, seen seasons, original criteria).
- Ledger: 1,178 records, 922 distinct events, 9 event dates, hash chain verified; far too few scored games (<= ~11 per model, 1-2 dates) to rate any model.
- Production models unchanged (nba-v2.1, ncaam-v2.0, nfl-v2.0, tennis logit_strong); shadow challengers nba-v3.0-pplay-shadow, ncaam-v3.0-kf. See research/MODEL_DESIGNATIONS.md.
- Scheduler local.apex.daily: six slots, thread-capped, lock prevents overlap; heavy jobs via apex.resources.
- Terminal: 12 pages, demo mode (APEX_DEMO=1), `npm test` 25 pass. Tests: `uv run pytest` 103 collected.
- Integrity: apex.integrity 3,133 files, 0 missing/unrecorded/changed.
