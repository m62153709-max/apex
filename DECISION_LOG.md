# Decision log
- 2026-12-13: one shared contract; metrics recomputed centrally from predictions so agents cannot hand-type results.
- 2026-12-13: no paid Monid calls (founder: no spending). Zero-price endpoints only.
- 2026-12-13: tennis-data.co.uk (403) and stats.nba.com (unreachable) not pursued or circumvented.
- 2026-12-13: tennis via TennisMyLife (non-commercial) because Sackmann match repositories were gone.
- 2026-12-13: installed libomp via Homebrew for xgboost (Homebrew auto-cleanup also removed old caches/logs).
- 2026-12-13: simulation and advanced mathematics merged into one agent; labs handle their own data engineering.
- 2026-12-13: after audit, fixed ledger backdating hole and scoring mixed-loss bug; INT-H04 set Inconclusive.
- 2026-12-14: Phase II agents isolated in labs/<lab>/phase2/; no deletes of others' files; only the auditor sets Replicated/Validated.
- 2026-12-14: a command that deleted a raw data file (to test protection) was denied by the permission classifier; dropped, tested on temp files instead.
- 2026-12-15: audit of Phase II (58 experiments): 22 Replicated, 28 Inconclusive, 8 Rejected, 0 Validated (all test seasons already seen).
- 2026-12-15: fixed apex.metrics.quantile_crps_each (unequal quantile levels were weighted equally); quantile-experiment scores shift on rescoring.
- 2026-12-15: forecast plugins now read audit statuses from research/audits/ at forecast time (ledger text is permanent); tennis publishes only the baseline winner model and drops the Rejected deciding-set forecast; NBA player forecasts labelled with the 1h-vs-~20h report horizon mismatch; NFL QB field labelled carry-forward.
- 2026-12-15: apex/prospective.py now scores tennis total games; 31 archive snapshots adopted into data manifests.
- 2026-12-15: installed LaunchAgent local.apex.daily (ops/schedule.py) as the Phase II brief asked; uninstall with `uv run python ops/schedule.py uninstall`.
- 2026-12-15: Monid: $0 endpoints only; $1 balance unspent; reporter-post trial (~$3-15) NOT authorised, awaits founder.

## 2026-12-16 Strategic pivot to a single primary sport
Founder directed single-sport specialisation. Decision: NBA primary with a data gate (deadline 2027-01-15), NFL fallback; tennis and NCAAM paused via ops/focus.json; nothing deleted; no spending. See research/STRATEGY_PIVOT.md.
