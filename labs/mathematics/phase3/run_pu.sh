cd 
R=labs/mathematics/phase3/results
for s in nba mlb atp wta; do uv run python -m labs.mathematics.phase3.exp_paramunc $s > $R/log_pu_$s.txt 2>&1; done
