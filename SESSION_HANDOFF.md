# Session handoff (2026-12-15, Phase III complete)

Resume: read this, `LAB_STATE.md`, `NEXT_ACTIONS.md`, then `research/PHASE3_FOUNDER_BRIEFING.md` and `research/MODEL_DESIGNATIONS.md`.

State: Phase III experiments and all three independent audits are done (`research/audits/AUDIT_PHASE3_*.md`; 0 Validated).
Shadow models `nba-v3.0-pplay-shadow` and `ncaam-v3.0-kf` are wired into `labs/basketball/prospective.py` (recorded beside production, never replacing it).
Scheduler `local.apex.daily` is installed (six daily slots; `uv run python ops/schedule.py status`). Ledger verifies (`uv run python -c "from apex import ledger; print(ledger.verify())"`).
Heavy jobs: `uv run python -m apex.resources run --name X -- <cmd>` (max 2 at once, nice 10, thread caps).
Public release: `python3 ops/release/build_public.py` builds the sanitized copy in `../APEX-public` (fresh history; the private history contains the author's personal email and must never be pushed).
Usage-limit recovery: all agents save intermediates; rerun `apex.scoring`, `apex.sync_audit`, `apex.registry`, `apex.prospective`, `apex.integrity`, `ops/health.py`, then `uv run pytest -q`.
Automatic resumption after a usage limit is NOT configured; a new Claude Code session must be started.
Pending founder decisions: ESPN collectors, Monid pilot ($0.25, needs spend + X-terms acceptance), code licence, see the briefing.
