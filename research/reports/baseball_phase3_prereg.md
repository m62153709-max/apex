# MLB Phase III pre-registration (written 2026-12-15, before any Phase III test metric)

Test seasons 2024-2026 were seen in Phase I and II: all results are "previously examined seasons". Splits as Phase II: warm-up
2015, train 2016-2021, validation 2022-2023, test 2024-2026. All selection (hyperparameters, variant choice) on validation only.
Test is evaluated once on frozen specifications. `n_variants_tried` is recorded in each experiment (every configuration whose
validation score was looked at). Corrected tables: suspended games excluded (labs/baseball/phase3/corrected.py).

## Step 1: suspended-game rerun (no new hypothesis)
MLB-E20 (=E08), E21 (=E15), E22 (=E16), E23 (=E19), E24 (=E17), identical specifications to Phase II on corrected tables.
Report change in primary-minus-baseline against Phase II. No thresholds changed.

## MLB-E25: dynamic hierarchical multinomial PA model (log score per PA, 7 classes)
Primary `dyn_full`: log-odds additive model league + batter + batter x opp-hand + pitcher + pitcher x bat-side latent abilities
(random-walk state space, Kalman/Newton filter, opponent-adjusted) + fixed effects (park ridge dummies, platoon, home, times
through order, pitch count, age, physics carry index) + Statcast quality covariates.
Baselines (both reported, identical rows, corrected tables): (a) Phase II tuned shrunk log5 (E21 `log5`); (b) strongest Phase II
APEX PA model (E21 `multinom`, with Statcast). Same information: Statcast, weather, hands, tto available to both.
Minimum meaningful effect (replaces the Phase II 0.001): **-0.0035 nats per PA (0.25% of the loss) vs `multinom`**, and -0.005 vs
`log5`. Rationale: Phase II best gain over log5 was -0.0022; a gain must be at least ~1.5x that to matter downstream
(K, HR probabilities feed every player pmf). Status rule: Preliminary only if CI upper < 0 and mean <= minimum vs `multinom`;
below minimum = Inconclusive however significant. Intervals: paired bootstrap clustered by date, game, batter and pitcher; the
widest is reported. Holm over the two primary comparisons.
Ablations (descriptive; each a retuned or refitted model on validation, no minimum): `static` (no drift, v0 retuned),
`onesided` (no opponent adjustment), `binary_per_class` (independent sigmoids renormalised), `no_platoon_state`, `no_statcast`,
`env_parkfactor` (site ridge + linear temp, wind, dome instead of physics index), `env_physics_only` (carry index, no site
dummies), `no_fatigue_tto`, `no_age`. Physics-vs-park-factor minimum: -0.0005 per PA (HR is 2.7% of PAs; the expected effect is
below this and a gain below it will be reported as Inconclusive).
Calibration: decile reliability for K, BB, HR probabilities, test.

## Downstream (only if compute allows; otherwise listed as not done)
MLB-E26 starter strikeouts with the E20 workload model and actual opposing lineup, swapping only the PA probabilities
(dyn vs multinom vs log5): minimum -0.5% of CRPS vs `multinom`. MLB-E27 team runs and totals from a base-out Markov game
simulator: minimum -1.0% CRPS vs NegBin-with-starter (E24).

## Freeze note (written before the test look, 2026-12-15)
Hyperparameters frozen from validation: data/processed/mlb_p3/e25/hp.json (per-class prior-variance multipliers mv, drift ratio r, kappa=0.5).
Tuning grids hit lower edges twice and were extended (grid1 17 runs, grid2 17, grid3 22): `n_variants_tried` = 64 filter configurations
plus 10 refitted variants. r hit the upper grid edge (0.2) for BB and HR in the last grid; validation score changed by 1e-5, so not extended.
The 1990-1999 out-of-era holdout (PROTOCOL_HOLDOUT.md) is game-level only (Retrosheet game logs, no PA events), so it cannot test a PA model:
not used. Downstream E26/E27 (simulator) were not done (compute/time); declared not done.
