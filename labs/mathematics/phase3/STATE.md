# MATH Phase III state (2026-12-15, final)
Prereg: research/reports/math_phase3_prereg.md. Report: research/reports/math_phase3.md. Hypotheses: research/hypotheses/phase3_math.json.
Library: labs/mathematics/phase3/lib/ (tests/test_math_phase3_lib.py, 14 pass). Data: phase3/data.py.
## Saved experiments (artifacts/predictions + research/experiments)
MATH-E25 (simulation), E26 NBA, E27 NFL, E28 MLB, E29 ATP, E30 WTA (dynamic vs Elo), E34-E36 (NFL additive QR),
E39/E40 (conformal), E41 NBA, E42 NFL, E43 MLB, E44 ATP (parameter uncertainty; WTA in results/MATH-E30_paramunc.json).
## Not run
E32/E33 (opponent adjustment), E37 (NBA QR/GAM), E38 (copula): library ready, experiments not run (compute budget).
E31 is a synthesis JSON, no experiment record: results/MATH-E31_drift_structure.json. Holm: results/holm.json.
## Intermediates
labs/mathematics/phase3/results/ (fits, summaries, predictions, logs); table cache data/processed/math_p3/nfl_table.parquet.
## Next
Opponent-adjustment and NBA QR/GAM/copula experiments if compute allows; auditor review of E26-E44.
