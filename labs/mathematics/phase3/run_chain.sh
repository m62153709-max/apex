cd 
R=labs/mathematics/phase3/results
uv run python -m labs.mathematics.phase3.exp_dynamic nba > $R/log_dyn_nba.txt 2>&1
for s in rec_yds rush_yds pass_yds; do uv run python -m labs.mathematics.phase3.exp_qr_nfl $s > $R/log_qr_$s.txt 2>&1; done
for s in mlb atp wta; do uv run python -m labs.mathematics.phase3.exp_dynamic $s > $R/log_dyn_$s.txt 2>&1; done
