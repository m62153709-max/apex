# NFL workload Phase III pre-registration (written 2026-12-15, before any test-season metric)

Code: labs/football/phase3/workload/ (data.py, baseline.py, model.py, run.py, experiments.py). Intermediates: data/processed/football_p3/workload/.
Data cutoff 2026-12-15. Rows: Phase II player-game table (same populations and event ids), 2026 week 14 excluded (402 rows, frozen raw files lack week-14 snaps, so labels are wrong). Training from 2013; validation 2018-2021 (rolling origin: each season fit on earlier seasons); test 2022-2026 are previously examined seasons (seen in Phase I/II), evaluated ONCE with the frozen specification below. Leakage test passed (leak_test.json).

## Models
- tuned: shrunk discounted rate x (share EW or raw EW) x team volume (own/opponent-allowance blend), absence renormalisation share/(1 - beta*vacated), empirical conditional quantile bins; coordinate descent (2 sweeps) on validation; half-life grid 1..48 games. Config frozen in baseline_config.json (about 40-70 validation evaluations per stat).
- structural (name `structural`): script-correlated Poisson-lognormal team volume; multinomial-logit shares with other bucket and availability/limited-role simulation; Dirichlet-multinomial counts; Beta-binomial catches with QB and weather effects; exponentially tilted empirical per-event yardage; QB attempts/completions/yards. Frozen hyperparameters: DEFAULT_HP with sf=0.0 (frailty chosen off on validation: yards CRPS no worse everywhere, e.g. pass_yds 43.78 vs 44.12), 1200 simulations per team-game, seed apex.SEED+season.
- comparators: Phase II baseline and Phase II primary (artifacts/predictions NFL-E12..E19, rescored with corrected quantile level weights), tuned.

## Primary comparisons (test, conditional on playing, cluster bootstrap by game date)
structural minus tuned quantile CRPS for targets (E23), receptions (E24), receiving yards (E25), carries (E26), rush yards (E27), pass attempts (E28), pass yards (E29). Minimum effect 1% of the tuned baseline CRPS (a gain below it is Inconclusive however significant). Holm over these seven. E22: tuned minus Phase II baseline (standardised stacked), minimum 1%. E30: unconditional mixtures with Phase II p(play), structural minus tuned, stacked standardised. E31: joint exceedance (QB x top receiver yards, receptions x receiving yards, carries x rush yards): simulated joint probability minus product of simulated marginals, log loss, minimum 0.003.
Secondary: structural minus Phase II primary; log score for counts (structural pmf vs negative-binomial around the tuned mean); 50/80/90/95 coverage; PIT deciles.
## Ablations (test, each a variant counted in n_variants_tried)
no_absence (all teammates available), no_lim (no limited-role regime), no_qb (no QB effect on catch/yards), no_script (no volume noise or pass/rush correlation), frailty_on (sf=0.15).
## Expectations
On validation the structural model had lower mean squared error than tuned for all seven stats but CRPS gains of well under 1% except possibly carries and pass attempts; pass yards was worse than tuned (too wide). Prediction: most primaries Inconclusive or below the minimum; this is registered before test.
