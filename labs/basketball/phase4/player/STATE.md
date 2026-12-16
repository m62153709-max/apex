# bb_player Phase IV STATE (BB-E59..E66)
Code: labs/basketball/phase4/player/ ; intermediates: data/processed/basketball_p4/player/ (all steps skip finished files; rerun is safe).
Prereg: research/reports/bb_player_phase4_prereg.md (with correction note). Frozen spec hash (families P, M, horizon, perf): ab7ade9b5363bb88fdcf580135e15e36b739a974bef9a42d9ffec7ed63a3b3ff (FROZEN_HASHES.json here).
## Done (validation, final definitions)
- part_ablate val, min_ablate val, part_floor, part_horizon val, perf_run val (+ rates_base for 2023-27, no scoring).
## Running / queued (via apex.resources)
- bb_p4_test1: part_ablate test -> min_ablate test -> part_horizon test -> perf_run test (log scratchpad/test1.log). Resume: rerun the same chain.
- bb_p4_gq (queued): gamqr val -> copula4 val. After val: write frozen_gamqr.json / frozen_copula.json, second freeze, then `gamqr test`, `copula4 test`.
## Next
analyze val|test [min]; summ_perf test; save_exps (E59..E65); hypotheses json phase4_bb_player.json; report bb_player_phase4.md.
## Resume commands
uv run python -m apex.resources run --name bb_p4_x -- uv run python -m labs.basketball.phase4.player.<module> val|test
## Update (end of session)
- BB-E59 test DONE and saved. Test chain killed after participation (machine load 10-36); no process of mine running.
- Remaining test runs (resume, in order): min_ablate test, part_horizon test, perf_run test; then gamqr val/test, copula4 val/test (second freeze needed first), save_exps for E60-E65.
- Report: research/reports/bb_player_phase4.md (states exactly which parts are validation-only).
- ALL test runs done; BB-E59..E65 saved; hypotheses phase4_bb_player.json; docs/NBA_ARCHITECTURE.md written.
