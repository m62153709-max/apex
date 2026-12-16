# Phase IV pre-registration: MLB event-level game simulator (MLB-E26+) and tennis filter ablations (TEN-E27+)
Written 2026-12-15 before any test-period game-level or ablation-test metric was computed. Protocol: PROTOCOL_PHASE4.md (+PHASE3, HOLDOUT).
Status words are author statuses only. Everything on 2024-26 (MLB) and 2024-26 (tennis) is SEEN data (L0): nothing here can be Validated.

## 0. What data exist (checked 2026-12-15)
- MLB event-level (Retrosheet `csvs`, plays/gameinfo/batting): 2005, 2011-2014 (fetched 2026-12-14 for replication labs REP-b TTOP/batting; never used by any
  forecasting model) and 2015-2026. NO event files for 1990-1999 on disk. `data/raw/mlb/holdout_gl_pre2000/` holds only game logs `gl1990..gl1999.zip`
  (one text file per year, 161 fields: line scores by inning, starting pitchers and lineups, team box totals). HEAD checks show the 1990s `csvs.zip` exist upstream
  (HTTP 200) but they are NOT downloaded and are not downloaded here (the PA model needs Statcast covariates and park tables that do not exist before 2015;
  a no-Statcast refit on an out-of-era library would be a different specification). The 1990s therefore support only a team-level run-distribution check (section 3).
- Statcast 2015-2026 (covariates in the frozen PA model), park dimensions, weather.
- Tennis: unchanged Phase III arrays (`labs/tennis/phase3/prep.arrays`).

## 1. MLB simulator specification (frozen after validation, see FROZEN.md in labs/baseball/phase4/)
Components (all estimated on 2016-2021 only unless stated; PA filter is the Phase III MLB-E25 `dyn_full`, hyperparameters from `hp.json` unchanged):
1. PA multinomial (classes out,K,BB,1B,2B,3B,HR): eta = league(t) + batter state (overall + split vs pitcher hand) + pitcher state (overall + split vs batter side)
   + fixed effects W (home, platoon, pit_bat, SP flag, times-through-order, pitch count, age, site dummies, carry index, 17 Statcast covariates). States are the
   posterior means after the last update strictly before the game date (random-walk variance growth is applied to the variance only).
2. Base-out transition: for every PA class and each of the 24 base-out states, the empirical joint distribution of (next state, runs) from all 2016-21 PAs, including
   baserunning events between PAs (steals, wild pitches, balks, pickoffs) and an `end-before-PA` hazard for half-innings ended by a non-PA out. The class `out` mixes
   HBP, errors, force/DP, sacrifices, as in the PA model. Extra innings: runner on second for seasons >= 2020. Bottom of 9th+: game stops when the home team leads;
   non-HR walk-off runs are capped at the winning run. 9 innings.
3. Pitch counts per PA: empirical pmf by outcome class (2016-21).
4. Starter exit: logistic hazard of a pitching change before each PA of the starter (pitch count, its square, times through order, runs allowed, lead, start-of-inning,
   runners, trailing 5-start mean pitch count). Reliever replacement hazard: logistic on batters faced by the reliever, pitch count, inning, lead, outs, start-of-inning.
5. Bullpen: one composite reliever per team = mean of the (overall + split) state vectors and fixed pitcher effects of that team's reliever PAs in the previous 30 days,
   separately for left- and right-handed relievers; hand of each new reliever drawn from the team's reliever hand mix. No individual bullpen usage, rest or leverage.
6. Lineup: the nine starters in batting order (first PA per lineup slot), no substitutions (pinch hitters/defensive changes ignored).
7. Optional layers chosen on validation 2022-23 only (n_variants_tried counts them): (a) draw ability uncertainty per simulated game from the filter variance
   (scale u in {0,1}); (b) game-level shock on the league out-vs-contact log-odds with sd sigma_g in {0, 0.03, 0.06} to represent unmodelled game-day conditions. Selection
   criterion: validation log score of the home+away run pmf pair (total-runs pmf), tie broken by the simpler setting.
8. Monte Carlo: N sims per game (primary variants N=3000, others 1500; seeds fixed by game id). MC inflation of the win log loss is about 1/(2N); the corrected
   value (subtract 1/(2N)) is reported as sensitivity only, the verdict uses the raw value.

Information variants (the four cells of the information study; the actual game events are never used):
- `full`: actual starting lineup and actual starting pitcher ("announced").
- `S_only`: actual starting pitcher; lineup projected = the 9 most frequent batters of the team over the previous 14 days in their modal slots (state as above).
- `L_only`: actual lineup, starter drawn uniformly from the team's last 5 distinct starters before the date.
- `none`: projected lineup and drawn starter.
Note: the Phase II baselines `no_announcement` (E22) and `with_starter` (E22/E24) use the actual starter and no lineup, so the like-for-like pairs are none<->no_announcement
and S_only<->with_starter. `full` is the lineup-informed model; it has no Phase II comparator.

## 2. MLB evaluation (test 2024-2026, seen; games = those scored in MLB-E22/E24; validation 2022-23 for development)
Baselines (all tuned on validation, same games): Phase II MLB-E22 `no_announcement`, `with_starter`, `elo` (tuned Elo); MLB-E24 independent NegBin team runs
(`negbin_no_announcement`, `negbin_with_starter`); and three new team models built here: tuned log5 (shrunk win% with home edge), Pythagorean (tuned exponent, prior-season
regression, log5 conversion), and tuned Elo (E22). Run-distribution baseline for totals/margins/extra innings: convolution of the two independent NegBin pmfs.
Primary comparisons (delta = challenger - baseline, negative better; paired bootstrap clustered by game date and by game, widest interval used; Holm over the
family m = 9 together with Q1-Q3 of section 3):
| id | challenger vs baseline | metric | minimum effect |
|---|---|---|---|
| P1 | S_only vs with_starter | home-win log loss | -0.002 |
| P2 | none vs no_announcement | home-win log loss | -0.002 |
| P3 | S_only vs NegBin(with_starter) convolution | total-runs CRPS | -0.02 runs |
| P4 | S_only vs same | home-minus-away margin CRPS | -0.02 runs |
| P5 | S_only vs same | log loss of "game goes to extra innings" (both recalibrated by a 2-parameter logistic on validation) | -0.002 |
| P6 | full vs none | home-win log loss (information value of lineup + starter; not a model-vs-baseline claim) | 0.002 (value threshold) |
Secondary (reported, outside Holm): runs-per-inning pmf calibration (innings 1-9 and extras; total variation distance of pooled predicted vs observed pmf, bootstrap CI),
shutout rate, P(total > 7.5, 8.5, 9.5) log loss, tuned log5/Pythagorean/Elo comparisons, a 2-parameter stack of logit(p_sim) with logit(p_with_starter) fitted on validation and
scored on test, information-value deltas for starter alone (S_only - none), lineup alone (full - S_only, L_only - none) on win log loss, total CRPS and margin CRPS, and the PA-level score
of the simulator PA model against saved MLB-E25 probabilities (a consistency check, must equal to 1e-6).
Expectation stated beforehand: win-probability gains are tiny (|delta| < 0.002); the simulator is more likely to help run-distribution calibration than win probability.
Status rule as Phase II: Preliminary only if CI below zero and the gain reaches the minimum; Rejected if the CI excludes a gain of that size; else Inconclusive.

## 3. Earlier era (1990-1999) team-level run-distribution check (game logs only; one look)
Frozen team-level model "inning-sim": team mean runs from a Poisson GLM on prior-games features (own run rate, opponent allowed rate, park factor from prior seasons, home) fitted on 1990-93;
shape from an inning-level model (runs per half-inning distribution = exponentially tilted league pmf from the 1990-93 line scores, per-inning-number mean multipliers, bottom-9th
truncation, extras without a free runner) rescaled so team mean matches; baseline = NegBin of the same mean (dispersion fitted 1990-93), and the Phase II-style Markov pmf is not
available without event data. Validation 1994-95, test 1996-99 (one look). Metrics: team-runs CRPS and log score (Q1), total-runs CRPS (Q2), log loss of extra innings (Q3),
runs-per-inning calibration and shutout rate (descriptive). Minimum effects: Q1 -0.005, Q2 -0.02, Q3 -0.002. Era caveat: backward-in-time, rules and run environment differ.

## 4. Tennis ablations (TEN-E27+; seasons 2024-26 seen; Phase III tests already looked at them)
Same data, tuning window 2014-2023, stand-alone calibrated log loss (temperature tau fitted on the tuning window), test 2024-2026. Every variant is searched with the same
coordinate search, step sizes, bounds and budget (220 evaluations, the budget actually used for the Phase III tuned Elo and dynamic filter) starting from the same default
hyperparameters; a warm-start sensitivity (same budget from the full model's optimum) is run for the ablations.
Dynamic filter ablations (each removed alone): `unc` (predictive uncertainty inflation g), `surface` (surface offsets), `decay` (time evolution: process variance q=qs=0 and no
volatility/age/rust/injury), `hier` (hierarchy: no shared overall ability, independent per-surface ability states). Baselines: tuned Elo with surface blending (Phase III `elo`,
which already has overall + surface ratings blended by w_s), Elo without surface blend (w_s=0, retuned), plain Elo (c, kappa5, beta_r, e0 only).
Comparisons (delta = left - right, paired bootstrap clustered by tournament start date, 2000 draws): dyn_full vs each ablation (4), dyn_full vs Elo-blend (1), per tour, family
m = 10 with Holm (separately for the MLB family above). Minimum effect -0.002 nats per match. n_variants_tried = every search evaluation (reported).

## 5. Amendments written before any simulator game-level output existed (2026-12-16)
1. Validation selection criterion for (u, sigma_g) is the mean of validation total-runs CRPS and margin CRPS of the `S_only` simulator (the simulator pmfs have Monte Carlo zeros,
   so a log score is not defined); ties go to the simpler setting. Selection runs use N=600 per game on 2022-23 (24 = 6 settings x 4 information variants are NOT run for selection; only `S_only`).
2. N per game: validation runs 1500 (all four variants, needed for the extra-innings recalibration and the stack); test runs 3000 for `full` and `S_only`, 1500 for `L_only` and `none`.
3. Frozen-PA-model identity: the Phase III filter maps raw `bathand` "B" (switch hitters) to "R"; the simulator keeps this mapping so that its PA probabilities equal MLB-E25 `dyn_full`
   (checked: pitcher-side starter PAs, 1,675 PAs of 40 games, max abs probability difference 7e-8; the refit of the model reproduces saved P_dyn_full exactly, max abs difference 0.0).
4. Holm family: m = 9 = P1-P6 plus Q1-Q3 (section 3). P6 is an information-value contrast, reported with its interval; it is included in the Holm family only for conservatism.
5. Transition tables, exit hazards and pitch-count pmfs were estimated first (2016-21; 990,596 base-out blocks, 0 fallback cells; starter-exit hazard 4.4% per PA, reliever 16.3% per PA).
