# intel Phase III state (2026-12-15)
Done: reporter proposal (`research/reports/monid_reporter_proposal.md`), source terms review
(`research/reports/data_source_review.md`), prereg (`research/reports/intel_phase3_prereg.md`), hypotheses
(`research/hypotheses/phase3_intel.json`), archive inventory (`labs/intelligence/phase3/archive_inventory.py` ->
`data/processed/intelligence_p3/archive_inventory.json`). Free Bluesky probe raw files: `data/raw/nba/intel_p3/`.
Running: nothing. n_variants_tried: 0. No Monid run, no spend. No experiment results (archive too small).
Next: founder answers on X terms/pilot cap and on ESPN/NBA terms; when the archive passes the gate (1,000 Q/D player-games,
100 Confirmed-lineup team-games, about March 2027) run INT-E10 once; Pilot 0 (Bluesky account verification) needs no spend.
Not touched: labs/intelligence/prospective.py, ledger, Phase I/II modules.

## Update 2026-12-15 (pilot prep and free-source plan)
Done: `labs/intelligence/phase3/pilot_monid.py` (dry-run default; needs APEX_MONID_PILOT_AUTHORIZED, APEX_MONID_X_TERMS_ACCEPTED and --execute;
ledger `data/processed/intelligence_p3/pilot_spend.json`; cap $0.25), `tests/test_monid_pilot_guard.py` (8 pass, mocked),
`research/reports/monid_pilot_runbook.md`, `research/reports/free_source_evaluation_plan.md` (incl. collector extension proposal and
unresolved permissions table). Never executed: no Monid run, no spend, no X use; pilot_spend.json does not exist.
Missing before any run: frozen `accounts_v1.json`, `pilot_windows_v1.json`, re-inspected prices, founder X-terms decision.
Next: founder answers (X terms, pilot, NBA permission, ESPN, team feed terms); optionally apply posts_collector proposal; E10 gate about March 2027.
Unresolved permissions: X, NBA.com (database clause, lineups 404), ESPN site.api, team feeds, Bluesky account verification, nflverse upstream.
