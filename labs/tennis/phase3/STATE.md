# Tennis Phase III state (2026-12-15)
DONE: ratings tuned (data/processed/tennis_p3/ratings_{atp,wta}.json); validation (phase3_config.json); prereg research/reports/tennis_phase3_prereg.md;
frozen spec FROZEN.md (+FROZEN_HASHES.json); test stage: TEN-E17..E24 saved; older-era look (1996-99): TEN-E25/E26 saved; hypotheses research/hypotheses/phase3_tennis.json;
report research/reports/tennis_phase3.md; test summaries data/processed/tennis_p3/test_summary_{atp,wta}.json (calibration tables).
NOT DONE: ablations (ablate.py written, never run); prospective plugin (not proposed); audit.
NEXT: independent audit; optional ablate.py (budget 50 per component); fix ATP eta bound if specification is revisited (new spec version, resets looks).
UPDATE 2026-12-16 (Phase IV): the ablations were run in labs/tennis/phase4/ablate4.py (frozen, FROZEN.md there), TEN-E27 (ATP) / TEN-E28 (WTA); results in
research/reports/mlb_tennis_phase4.md. ablate.py in this folder remains unrun (superseded). Dynamic filter beats tuned Elo-with-surface-blend by -0.0039 (ATP) / -0.0035 (WTA)
log loss on seen 2024-26; time evolution and hierarchy are the load-bearing components, uncertainty inflation adds nothing.
