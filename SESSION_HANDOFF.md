# Session handoff (2026-12-16, Phase IV in progress; paused at a usage limit, resets 09:50 ET)

Resume: read this, `LAB_STATE.md`, `NEXT_ACTIONS.md`, `research/PROTOCOL_PHASE4.md`, `research/PHASE3_FOUNDER_BRIEFING.md`.
Automatic resumption is NOT configured: a new Claude Code session must be started and the agents resumed by SendMessage (names below).

Done in Phase IV so far
- Ops: stale wait-loop shells stopped; scheduler `local.apex.daily` healthy (ledger verifies, ~1,885+ records); ESPN extraction paused by `ops/source_policy.json` (enforced in `apex.data.fetch`; daily reports `paused`, not errors). Consequence: NBA/NCAAM/tennis forecasting + reconciliation effectively stopped until cleared replacements exist (`research/reports/phase4_data_sources.md`: only NFL, weather, NBA injury PDF cleared; NBA results ~40% via TheSportsDB; NCAAM/tennis fixtures/NBA box scores: none cleared). Founder must decide on sportsdataverse (ESPN-derived).
- New: `ops/weather_archive.py` + LaunchAgent `local.apex.weather` (3-hourly Open-Meteo forecast archive; idle outside lead windows), `apex/resources.py` limiter, `CHANGELOG.md`, paused-state in terminal (npm test 27 pass).
- NFL player workstream (NFL-E40, E42..E53) done and audited (`research/audits/AUDIT_PHASE4_NFL.md`: 0 Validated, 2 Replicated [E52 copula dependence scoped, E53 key-number margin reweight out-of-era], 5 Inconclusive, 6 Rejected).
- MLB simulator + tennis ablations done (MLB-E26..E29, TEN-E27/E28; `research/reports/mlb_tennis_phase4.md`), author statuses only; **independent audit INTERRUPTED** (agent aa3a600a4afcbe722: resume with SendMessage; output `research/audits/AUDIT_PHASE4_MLB_TENNIS.md` + MLB-E26..E29, TEN-E27/E28 records).
- NBA player workstream (agent af602a5dd6e590cbe): BB-E59 participation ablation done (own report status +0.143 log loss; role +0.0049; teammate vacated minutes +0.0028; EB +0.0018; workload/opponent ~0). Validation-only: minutes ablation, irreducible error, horizon curve, opponent adjustment. **Remaining runs** (see `labs/basketball/phase4/player/STATE.md`): min_ablate test, part_horizon test, perf_run, gamqr/copula4 validation then second freeze and test, save_exps E60+. Then an independent audit of BB-E59.. (not started).

After agents finish
1. `uv run python -m apex.scoring`, `apex.sync_audit`, `apex.registry`, `apex.prospective`, `apex.integrity`, `ops/health.py`, `uv run pytest -q`.
2. Public repo (`../APEX-public`, remote origin m62153709-max/apex, PUBLIC): `python3 ops/release/build_public.py` (set APEX_GIT_NAME=m62153709-max, APEX_GIT_EMAIL=229685289+m62153709-max@users.noreply.github.com), commit, push, check CI. No licence change without founder approval. Never push the private history (it holds the personal email).
3. Write `research/PHASE4_FOUNDER_BRIEFING.md`.
Heavy jobs: `uv run python -m apex.resources run --name X -- <cmd>` (max 2).
