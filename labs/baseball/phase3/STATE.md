# MLB Phase III STATE (updated 2026-12-15)
Done: see report. Saved E20-E25.
dynpa.py (filter), run_e25.py (tune/fit), eval_e25.py (test once).
Running/next: rerun_corrected.py pamodel->players->team (E21, E20/E23, E22/E24) log scratchpad rerun.log;
run_e25 tune (regridded, hp.json) -> fit -> (after E21) eval_e25. Then hypotheses phase3_mlb.json, report baseball_phase3.md,
FROZEN.md + one look at 1990-1999 holdout (PROTOCOL_HOLDOUT.md) only if feasible.
Intermediates: data/processed/mlb_p3/ (pa_ctx.parquet, e25/*).
