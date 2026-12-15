# MLB Phase III report (2026-12-15)
Pre-registration: `baseball_phase3_prereg.md`. Code: `labs/baseball/phase3/`. State: `labs/baseball/phase3/STATE.md`. All authors' statuses, unaudited; test seasons 2024-26 previously examined.

## Step 1: suspended-game leakage
Retrosheet keys the 36 suspended games to the original date. The plays file has no segment dates, so `corrected.py` excludes those game ids from every table (features and labels). Statcast is already keyed by real play date. Test `tests/test_mlb_suspended.py` (3 tests, ~33 s pytest on a 2018 May-June fixture): (1) corrected tables contain no suspended gid; (2) scrambling every outcome whose true date (resumption date) is after a cut inside the WAS 2018-05-15 to 06-18 window leaves workload and participation features of earlier games byte-identical; (3) the uncorrected pipeline does change, so the test has power.
Reruns on corrected tables (test, paired date-clustered bootstrap), primary minus baseline:
| Phase II | corrected | Phase II delta | corrected delta |
|---|---|---|---|
| E08 SP strikeouts CRPS | MLB-E20 | -0.02456 [-0.0305,-0.0185] | -0.02499 [-0.0311,-0.0190] |
| E15 PA log score | MLB-E21 | -0.00223 | -0.00225 [-0.00249,-0.00200] |
| E16 home win log loss | MLB-E22 | -0.00212 | -0.00210 [-0.00332,-0.00084] |
| E19 team hits CRPS | MLB-E23 | -0.02892 | -0.02909 [-0.03286,-0.02542] |
| E17 team runs CRPS (extra) | MLB-E24 | -0.00574 | -0.00568 |
Results are unchanged (<=0.0004 shift; fewer test rows by 15-584). The earlier exclusion-bound estimate was right. Intermediates: `data/processed/mlb_p3/step1_compare.json`.

## Step 2: MLB-E25 dynamic hierarchical multinomial PA model
Likelihood: y_i ~ Categorical(softmax(0, eta_i)), classes out(ref),K,BB,1B,2B,3B,HR.
eta_ic = L_c(t) + a^B_c(b,t) + a^{B,h}_c(b,t) + a^P_c(p,t) + a^{P,s}_c(p,t) + x_i'W_c, with L_c the trailing-365-day league log-odds, h/s the opposing hand/side split states.
Latent: a(t+s) = a(t) + N(0, q_c s), a(debut) ~ N(0, v0_c); split states prior variance kappa v0_c (kappa=0.5). v0_c = mv_c x method-of-moments variance of true talent (player-seasons >=150 PA, 2015-21); q_c = r_c v0_c/365. Tuned on validation (mv .1-.2, r .02-.2).
Estimation: day-batched extended-Kalman/Newton update per component, m <- m + V sum s/(1+Vtot I), V <- V - V^2 sum I/(1+Vtot I), s = y_c-P_c, I = P_c(1-P_c); batter and pitcher updated jointly. Fixed effects W (home, platoon, pit_bat, tto, pitch count, age, physics carry index = -54.5(rho-1.2)+0.078 wind_out-(fence-400) ft, ridge site dummies, 17 Statcast covariates): ridge multinomial ML with filter abilities as offsets; one backfit round. Compute: filter ~6-30 s per pass, FE fit minutes (single thread). Failure modes: diagonal/day-batched approximation; observed (not forecast) weather and in-game state; tuning grids hit edges twice (regridded; n_variants_tried 64 filter configs + 10 variants).
Test log score per PA (n=548,640): league 1.4340, log5 1.4122, Phase II multinom 1.4100, **dyn_full 1.4098**.
| comparison | delta | 95% CI (widest of date/game/batter/pitcher) | minimum | verdict |
|---|---|---|---|---|
| dyn_full - log5 | -0.00246 | [-0.00277,-0.00214] | -0.005 | below minimum |
| dyn_full - multinom | -0.00020 | [-0.00046,+0.00007] | -0.0035 | not significant |
Status Inconclusive. Calibration (ECE decile) K .0035 / .0031 / .0034, BB .0030 / .0017 / .0024, HR .0012 / .0029 / .0012 for dyn / multinom / log5.
Ablations (dyn_full minus variant; negative = component helps): no Statcast -0.00171; no fatigue/tto -0.00049; opponent adjustment -0.00027; binary-per-class -0.00024; age -0.00013; drift (static) -0.00002 [-0.0001,+0.00008]; platoon split state -0.00003. Environment: park-factor dummies with linear weather **beat** the physics carry index (physics_park minus park_factor +0.00023 [+0.00017,+0.00029]); physics-only (no site dummies) is worse than physics_park by 0.00033. MLB-H25 Rejected at the -0.0005 minimum.
Reading: opponent-adjusted state-space abilities reach the Phase II best model but do not exceed it meaningfully; Statcast quality is the largest component; abilities in MLB are close to static over the validation window under this model, so dynamics add nothing detectable.
Not done: E26/E27 (game simulator: starter K, batter stats, team runs/totals) for time/compute; the 1990-99 holdout (game logs only, no PA events) cannot test a PA model; no prospective plugin proposed (off-season, gain below minimum). No FROZEN.md hash was produced.
Experiments saved: MLB-E20, E21, E22, E23, E24, E25. Hypotheses: `research/hypotheses/phase3_mlb.json`.
