# NFL team workstream STATE (2026-12-15, final)
Done: fits theta_{noqb,full,epa}_2017 (data/processed/football_p3), elo_2017.json, disc_full_2017.json, final_results.json (all numbers),
experiments NFL-E32,E33,E34,E35,E36,E37,E39 saved; hypotheses research/hypotheses/phase3_nfl_team.json; prereg research/reports/nfl_team_phase3_prereg.md.
Run end to end: uv run python -m labs.football.phase3.team.fit full 2017 (also noqb, epa), elo_base 2017, final.
Not run: E38 (OL/pass-rush interactions), E40 (season MC; only coverage/key-number calibration in final_results.json), split o/d variant, refit on <=2021.
2003-05 look done once (in final_results.json "pre"); no FROZEN.md written (nothing warrants prospective proposal).
