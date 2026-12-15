# FROZEN specification (bb_perf), 2026-12-15, before test seasons 2025-2027 were scored
Models: full = Gamma-Poisson filter + context factor + player dispersion; decomposition for pts and fg3m;
simple = tuned EW rate x same context factor; PRA = Gaussian copula (corr from 2023), conditional marginals.
Walk-forward: hyperparameters refit each season on seasons 2017..s-1 (burn-in 2015). Files: core.py run_folds.py
score.py copula.py pra.py. sha256 over those files recorded in FROZEN.sha256.
