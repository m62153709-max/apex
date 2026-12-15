# bb_ncaam STATE (Phase III, BB-E49..E58)
Started 2026-12-15. Data cutoff 2026-12-15 (EVAL_CUTOFF of Phase I = 2026-12-14T01:00Z kept for reproducibility).
## Done
- acquire.py: NCAAM player box 2011-2027, team box+schedules 2003-2010 fetched (data/raw/ncaam/..., manifest ncaam.jsonl)
- data.py, kf.py (hierarchical dynamic margin filter), elo2.py (tuned Elo baseline), tune.py (identical search protocol)
## Running
- tune elo (120 random + 240 local) then kf (120 random + 60 local); logs data/processed/basketball_p3/tune_{elo,kf}.json
## Next
- possession (o/d/pace) filter; heads (gauss/t/mixture, heteroscedastic); calibration tables; continuity; prereg; test once; holdout 2007-2010
- 09:03 resumed after usage limit; tune_elo done (best obj 0.53353, 360 trials); tune kf restarted (workers=1, 120 rand+72 local)
- kf tuned (240 trials, val obj 0.52745; elo 0.53353). kfp reduced tuning running (tune_kfp.log)
- 13:2x kfp tuning stopped at 5 trials (n=5: start + 4; none better than START 0.52777) due to load; superseded: 9 trials finished, frozen kfp = best of 9
- frozen+prereg written; running run_test.py (saves E49-E56,E58)
- run_test done, E49-56,58 saved. next: analysis.py, run_holdout (one look), hypotheses, report
- DONE: report, hypotheses, E49-58 saved (E57 holdout). 2026-12-15
- shadow.py + tests/test_bb_ncaam_shadow.py (7 pass), refrozen (refreeze_shadow)
