# bb_perf Phase III pre-registration (written 2026-12-15, before any test-season metric)

Seasons: selection/validation 2023-2024 (walk-forward, hyperparameters refit each season on seasons strictly before it,
burn-in from 2015). Test 2025-2027 ("previously examined seasons", scored once with the frozen specification).
Data cutoff 2026-12-15.

## Models
- Baselines: (a) Phase II `minutes_rate_boost` (BB-E10..E14 pmfs, same p_play) and Phase II tuned shrunk-EW baseline;
  (b) strong simple: tuned shrunk EW rate x minutes x the SAME context factor (opponent, pace, environment, home, rest,
  usage redistribution) with group-level NB dispersion; (d,k) tuned per fold on training NB likelihood.
- Primary `full`: Gamma-Poisson local-level filter with role-level pooling, season discount, context factor f applied
  inside the exposure, player-specific shrunk dispersion. Stats: pts, reb, ast, fg3a, fg3m (+PRA).
- Alternatives selected on validation only: pts and fg3m via decomposition (FTA, 2PA, 3PA with Beta-Binomial makes) vs
  direct; usage redistribution structural (r^rho) vs raw vacancy features; Gaussian copula vs independence for PRA.
- Ablations: no pooling, no dynamics, no opponent/environment, no usage redistribution, global dispersion, no copula.

## Metrics
Per-stat CRPS and log score via apex.metrics.pmf_scores, coverage, PIT, correlation recovery, PRA CRPS. Conditional on
playing at true minutes, and unconditional (shared Phase II p_play and GBM minute nodes). Date-clustered bootstrap.
Primary contrasts: full minus strong-simple and full minus Phase II boost, unconditional CRPS, per stat.
Minimum meaningful effect: 1.0% relative CRPS improvement over the strong simple baseline (pts 0.02, reb 0.008,
ast 0.006, fg3a 0.007, fg3m 0.003 absolute). Below it: Inconclusive. Holm over the five stat primaries.
Variants are counted in n_variants_tried. Author statuses only.

## Amendment 1 (2026-12-15, before any test-season metric)
Scope reduced for compute: ablations (no_pool, no_dyn, no_opp, no_usage, no_pdisp, usage_raw) run on validation folds
2023-2024 for pts and ast only; the frozen test run fits `full` and `simple` only. Selections made on validation
(2023-24) alone: pts and fg3m use the attempts x Beta-Binomial decomposition; reb, ast, fg3a use the direct filter;
usage redistribution = structural ratio r^rho; PRA uses a Gaussian copula over (pts, reb, ast, 3PM) with correlation
estimated on 2023 only. A bug in the PRA sampler (participation drawn once per row, antithetic pairing in the CRPS
estimator) was fixed during validation; no test number existed then. Minimum effects are as above.
