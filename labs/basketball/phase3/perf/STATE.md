# bb_perf STATE (BB-E29..E38)
## Done
- prep.py: shots.parquet (FGA/FGM/FTA/FTM) -> data/processed/basketball_p3/perf/
- core.py: Gamma-Poisson / Beta-Binomial sequential filters (padded vectorised), context factor GLM (opp, pace, env, home, rest, usage redistribution r^rho), player-specific dispersion tracker. Smoke test on pts, fold 2023: 23 s per stat fit.
## Running
- p2ref.py (background): Phase II minute nodes, boosted rates, tuned baseline rates per season -> data/processed/basketball_p3/perf/p2ref_<season>.npz (log p2ref.log)
## Next
- prereg (research/reports/bb_perf_phase3_prereg.md) BEFORE test metrics
- fold runner (val 2023-24, then frozen test 2025-27), strong simple baseline, ablations, copula, decomposition, scoring, hypotheses json, report
## Resume log (after usage limit)
- p2ref_2023..2026.npz exist; 2027 pending. fold_*.parquet none yet. chain.sh (data/processed/basketball_p3/perf) runs val folds 2023,2024 then p2ref 2027; writes VALDONE.
- Next: score.py on 2023 2024 (val), pick variants, then run_folds 2025 2026 2027 + score.py once (frozen), experiments save, report.
- Validation 2023-24 done (scored_*.pkl, pra_2024.json). Frozen; test chain (chain_test.sh) running -> TESTDONE marker. Then: experiments.py (save BB-E29..), hypotheses json, report.
- DONE: BB-E29..E33 saved (all Inconclusive), research/hypotheses/phase3_bb_perf.json, research/reports/bb_perf_phase3.md. Nothing running.
