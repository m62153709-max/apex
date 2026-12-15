# Mathematics Phase III: shared machinery and cross-sport structure (2026-12-15)

Research output only; nothing here is betting advice. All test seasons were examined in Phase I/II ("previously examined seasons"); no result is Validated. Pre-registration: `research/reports/math_phase3_prereg.md` (written before test metrics). Code: `labs/mathematics/phase3/`; intermediates: `labs/mathematics/phase3/results/`; hypotheses: `research/hypotheses/phase3_math.json`; state: `labs/mathematics/phase3/STATE.md`. Tests: `tests/test_math_phase3_lib.py` (14 pass).

## 1. Library API (labs/mathematics/phase3/lib/)
No new dependencies (numpy, scipy, statsmodels, sklearn, xgboost only).
- `statespace`: `local_level_filter/mle/em`; `Params(q,r,hfa,rho,tau,p0)`; `run_gaussian(i,j,y,home,season,n_teams,prm,full_cov=False,return_state=False)`; `run_logistic(...)`; `run_elo(...)`; `fit_filter(...)` (type-II ML, Nelder-Mead); `fit_elo(...)` (same optimiser, NLL or CRPS); `laplace_hyper_posterior(nll_fn, theta_hat)`.
- `hier`: `hier_gaussian_em`, `crossed_ratings_em`, `ridge_ratings`, `iterative_srs`, `hier_count_laplace` (Poisson/NegBin random intercept), `nb_alpha_ml`.
- `copula`: `pit_jitter`, `fit_gaussian_copula`, `sample_uniforms`, `energy_score`.
- `quantile`: `fit_quantile_irls`, `AdditiveQuantile(taus, smooth, n_knots, lam)`, `enforce_monotone`, `xgb_quantiles`.
- `conformal`: `levelwise_shift`, `apply_shift`, `cqr_width`, `scale_conformal`, `rolling_levelwise`.
- `gam`: `fit_gam`, `predict_gam`, `cv_gam` (statsmodels GLMGam, chronological penalty selection). Written and unit-untested beyond import; not used in an experiment.
- `mc`: `crps_samples`, `gaussian_mixture_crps` (closed form), `pinball_each`, `quantile_crps` (delegates to `apex.metrics.quantile_crps_each`, the corrected level-weighted version), `mc_se`.
Experiment drivers: `exp_dynamic.py` (E26-E30), `exp_qr_nfl.py` (E34-E36), `exp_conformal.py` (E39-E40), `exp_paramunc.py` (E41-E44), `exp_sim.py` (E25), `exp_drift_structure.py` (E31).

## 2. Mathematics of the rating framework (E25-E31, E41-E44)
Likelihood. Team/player k has latent rating h_k. Game g with sides a,b: Gaussian margin y_g ~ N(h_a - h_b + hfa*home_g, r) (NBA, NFL, MLB), or P(y_g=1) = sigmoid(h_a - h_b) (ATP, WTA; sides ordered alphabetically, y=1{A won}).
Latent dynamics. Per game played: h_k <- h_k + w, w ~ N(0,q) (drift q per game). At a team's first game of a new season: h_k <- rho h_k, P_k <- rho^2 P_k + tau. Unseen entity: h=0, P=p0 (hierarchical prior).
Estimation. Diagonal assumed-density Kalman filter (per-team variance P_k; a full-covariance version exists and is a ablation for the unit tests). Gaussian update: S = P_a+P_b+r, gain P_a/S, P_b/S. Logistic update: extended-Kalman on the pseudo-observation (y-p)/(p(1-p)) with noise 1/(p(1-p)); predictive p = sigmoid(d / sqrt(1 + pi V/8)), V = P_a+P_b. Hyperparameters (q,r,hfa,rho,tau,p0) maximise the exact one-step predictive log-likelihood over the estimation window (type-II ML, Nelder-Mead; p0 bounded to [1e-3, 5000]; tennis fixes r=1, hfa=0). The dynamic filter nests q=0 (static within season, "kf_seasonal": hierarchical pooling via rho, tau, p0), so it is fitted from two starts (default and the seasonal optimum) and the better is kept. Elo: h_a += K(1+c/(1+n_a/10))(y-m); K, rho, hfa, c (and sd s) tuned on the SAME window by the SAME optimiser, on NLL (primary baseline) and on CRPS (margin sports).
Priors. Flat on the transformed hyperparameters; N(0,p0) on initial ratings. Identifiability: p0 is weakly identified (it only affects warm-up seasons; it hits the 1e-3 floor in NFL/NBA fits); q is identified from within-season rating changes, tau/rho from the offseason. Cost: O(G) per pass (NBA 0.2 s, MLB 0.5 s, ATP 0.9 s, 150-500 passes per fit, 1 core). Failure modes: ridge in the likelihood (p0), diagonal approximation ignores rating correlations, one global drift for all entities, ties scored as margin 0 (NFL).
Parameter uncertainty (E41-E44). Laplace: theta=(log q, log r, hfa, logit rho, log tau) ~ N(theta_hat, H^-1), H = finite-difference Hessian of the negative log marginal likelihood on train+val, 24 draws, filter rerun per draw, equal-weight Gaussian mixture (exact mixture CRPS).
Splits (as pre-registered): NBA train 2006-2018 / val 2019-2022 / test 2023-2027; NFL 2003-17 / 2018-21 / 2022-26; MLB 2005-21 / 2022-23 / 2024-26; tennis 2005-20 / 2021-23 / 2024-26. Fit A (train) is scored on val; fit B (train+val) frozen and scored once on test. n_variants_tried: 2 fits per model x 4-5 models per sport (recorded in the meta).

## 3. Results

### Dynamic vs static strength (E25-E31)
E25 simulation (NBA-like world, 10 replicates per world): in the dynamic world (q=0.10) the ML estimate is q_hat 0.091 (sd 0.033, 10% bias); in the static world q_hat median 0.0001 (mean 0.005). kf_dyn beats tuned Elo by 0.0345 CRPS (se 0.015; 0.5%) in the dynamic world and by 0.013 in the static world. The estimator works and the gain is detectable when drift exists.
Test results, primary kf_dyn minus Elo (lower is better; CRPS for margin sports, log loss for tennis). Holm over 14 tested primaries (see section 5):
| Sport | kf_dyn | Elo | difference [95% day-cluster CI] | min effect | status | vs q=0 (kf_seasonal) |
|---|--:|--:|---|--:|---|---|
| NBA E26 | 7.8908 | 7.8993 | -0.0086 [-0.0166, -0.0007] | 0.02 | Rejected (below minimum) | -0.0221 [-0.0368, -0.0077] |
| NFL E27 | 7.1962 | 7.1875 | +0.0088 [-0.0014, +0.0191] | 0.03 | Rejected | -0.0221 [-0.0365, -0.0076] |
| MLB E28 | 2.4763 | 2.4763 | +0.0000 [-0.0001, +0.0001] | 0.007 | Rejected | -0.0003 [-0.0017, +0.0010] |
| ATP E29 | 0.6325 | 0.6327 | -0.0002 [-0.0007, +0.0003] | 0.001 | Rejected | -0.0009 [-0.0023, +0.0006] |
| WTA E30 | 0.6239 | 0.6243 | -0.0004 [-0.0013, +0.0004] | 0.001 | Inconclusive | -0.0003 [-0.0013, +0.0006] |
- Elo tuned on CRPS is no better than Elo tuned on NLL (NBA 7.9002, NFL 7.1867, MLB 2.4765).
- NBA against the existing APEX models on the same 5651 games: kf_dyn 7.8908 vs MATH-E19 `kalman` 7.8644 (kf_dyn worse by 0.026 [+0.009, +0.044]) and `elo_linear` 7.9038 (kf_dyn better by 0.013 [-0.031, +0.005]). The Phase I Kalman (drifting home advantage) is still the best of these.
- Validation (fit A) agrees: NBA kf_dyn 7.694 vs Elo 7.693; MLB and tennis within 0.001.
- Conclusion: a properly estimated dynamic state-space model reliably beats a static-within-season pooled model on NBA and NFL (about -0.022 CRPS each) but does not beat a well-tuned Elo by the pre-registered minimum in any sport. The Elo with a new-entrant boost is itself a near-optimal dynamic estimator.

### Does the optimal drift differ by sport? (E31, descriptive; results/MATH-E31_drift_structure.json)
| | q per game | games/team-season | q per season | q_season / r | rho | tau | steady gain K | memory (games / seasons) | Laplace sd log q |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| NBA | 0.100 | 83.5 | 8.4 | 0.058 | 0.63 | 6.9 | 0.026 | 76 / 0.9 | 0.15 |
| NFL | 0.508 | 16.8 | 8.5 | 0.053 | 0.63 | 12.2 | 0.055 | 36 / 2.1 | 0.41 |
| MLB | 0.0011 | 158 | 0.17 | 0.009 | 0.70 | 0.081 | 0.0076 | 263 / 1.7 | 0.25 |
| ATP (logit) | 0.0047 | 29.2 | 0.14 | 0.035 | 0.967 | 0.042 | 0.034 | 58 / 2.0 | 0.10 |
| WTA (logit) | 0.0040 | 26.5 | 0.105 | 0.026 | 0.974 | 0.123 | 0.031 | 64 / 2.4 | 0.14 |
(q_season / r uses r_eff=r for margins and 4 for logit; units differ between margin and logit sports, so only the within-type comparison and the memory column are comparable.) Findings: (i) in per-season terms NBA and NFL have the same drift variance relative to game noise (0.058 vs 0.053) while MLB is about 6x smaller, i.e. MLB ratings are the most stable relative to game noise; (ii) effective memory is 0.9 seasons in NBA and 1.7-2.4 seasons elsewhere; (iii) offseason regression to the mean is strong for team sports (rho 0.63-0.70) and negligible for tennis players (0.97), who carry strength across years; (iv) the drift variance is a small share (41-77%) of between-season rating change, the rest being the offseason jump. Statistical caveat: only NBA vs the rest and MLB vs NBA/NFL are separated by more than 2 Laplace sd; NFL vs MLB vs tennis are not distinguishable. This is a descriptive structural fact from one frozen fit per sport, not a hypothesis test.

### Quantile regression as a strong baseline (E34-E36, NFL, conditional on playing; E37 NBA not run)
Additive P-spline QR (hyperparameters from validation 2018-21: lambda 30/300/300, smooth key columns, sqrt transform for yards except passing) on exactly the Phase II rows and features; quantile CRPS (corrected level weights). Test CRPS and challenger minus comparator:
| Stat | baseline | qgb | mc | blend (APEX primary) | aqr | linear QR | aqr - blend [CI] | % of blend | aqr - qgb |
|---|--:|--:|--:|--:|--:|--:|---|--:|---|
| Receiving yds E34 | 12.484 | 12.415 | 12.313 | 12.328 | 12.279 | 12.352 | -0.0485 [-0.0755, -0.0215] | -0.39% | -0.136 (Preliminary vs qgb) |
| Rushing yds E35 | 12.194 | 12.131 | 12.103 | 12.059 | 12.012 | 12.129 | -0.0470 [-0.0922, -0.0023] | -0.39% | -0.119 |
| QB passing yds E36 | 41.634 | 40.622 | 40.678 | 40.452 | 40.393 | 40.428 | -0.0588 [-0.3219, +0.1994] | -0.15% | -0.229 |
A cheap penalised additive quantile regression (about minutes to fit, no trees) matches the Phase II qgb+MC blend and slightly beats it (0.15-0.39%, below the pre-registered 1% minimum, so Rejected as an improvement; non-inferior within 1% in all three). It clearly beats the Phase II quantile boosting alone and the tuned empirical baseline. Linear QR is 0.2-0.6% worse than the additive version. Test coverage 80%/95%: aqr 0.850/0.959 (rec), 0.806/0.927 (rush), 0.806/0.949 (pass) vs blend 0.851/0.966, 0.816/0.956, 0.818/0.954. Important baseline result: the complex boosted/MC machinery adds nothing over a penalised additive QR on these features. GAM (count) and NBA player stats were not run.

### Conformal recalibration without new information (E39, E40)
E39 quantile forecasts (11 Phase II quantile experiments with val and test rows; calibration on each source's validation rows): pooled relative CRPS -0.035% [-0.043, -0.027] static, -0.044% rolling; median experiment change about 0; best NFL-E19 snaps -0.33%. Rejected against the 0.5% minimum: the Phase II quantile forecasts are already well calibrated.
E40 Gaussian forecasts (31 experiments; mean shift + sigma scale from validation): pooled relative CRPS -0.99% [-1.08, -0.90], formally Preliminary, but concentrated in MLB-E07 (-4.6%), TEN-E05 (-3.1%), TEN-E06 (-2.4%); median experiment change about 0 and the intelligence experiments INT-E02/E05/E09 get worse by 1.2-2.5%. Row-pooling gives the large MLB-E07 file (84k rows) most weight. Honest reading: recalibration helps where a source's sigma is systematically mis-scaled (MLB E07, tennis totals) and is otherwise neutral or harmful; do not apply globally.

### Parameter-uncertainty propagation (E41-E44)
Plug-in vs Laplace-mixture over hyperparameters, test: NBA CRPS -0.0007 [-0.0018, +0.0004]; NFL +0.0015 [-0.0015, +0.0046]; MLB +0.0001 [-0.0001, +0.0003]; ATP log loss -0.00006 [-0.00010, -0.00002] (below 0.0005 minimum); WTA +0.000002. Predictive sd changes by under 0.1% and 80% coverage by under 0.4 points. Hyperparameters are so well determined (Laplace sd of log q 0.10-0.41) that integrating them is irrelevant; latent-state uncertainty (already in the filter variance) is what matters. Status: Rejected (all below minimum).

## 4. Which cross-sport questions are answered
Answered: dynamic vs static and Elo with a common estimator (E25-E30); sport differences in drift (E31, descriptive); QR as strong baseline on NFL player quantiles (E34-E36); conformal recalibration (E39-E40); parameter-uncertainty propagation (E41-E44).
NOT run (compute budget, stated rather than hidden): opponent-adjusted estimation under unbalanced schedules (E32 simulation, E33 NCAAM; library functions `crossed_ratings_em`, `ridge_ratings`, `iterative_srs` are written and unit-tested), NBA player-stat QR/GAM vs boosted (E37), copula dependence for joint scores (E38; `copula` module tested). The hierarchical count (Laplace) model is tested but unused in an experiment. IDs E32, E33, E37, E38 stay Data unavailable / not run in `phase3_math.json`.

## 5. Multiplicity (Holm over the 14 primaries actually run; results/holm.json)
Raw (day-cluster bootstrap two-sided) / Holm: E26 0.031/0.31, E27 0.093/0.74, E28 0.58/1, E29 0.38/1, E30 0.33/1, E34 0.0015/0.018, E35 0.039/0.35, E36 0.66/1, E39 0.00025/0.0035, E40 0.00025/0.0035, E41 0.20/1, E42 0.34/1, E43 0.34/1, E44 0.0075/0.083. After Holm only E34, E39 and E40 are significant, and none of E34/E39 meets its minimum effect (E40 does, but is concentrated in three experiments). The registered family had 14 primaries including three not run; the Holm family here is the 14 that were run.

## 6. Negative results and weaknesses
- No dynamic-strength model beat a tuned Elo by the minimum; the tuned Elo has the same mathematical structure (fixed-gain filter), which explains it.
- NFL/NBA p0 collapsed to the floor: the first (warm-up) season carries little information; this is harmless for scoring but means p0 is not interpretable.
- Diagonal filter ignores cross-covariance; one drift for all entities; no lineup/roster/injury information; tennis ratings ignore surface.
- Test seasons are previously examined; selection used validation only. QR hyperparameter grid has 8 configurations (n_variants_tried 9 including linear); lambda 30 was the lowest grid value in E34 (edge flagged in summaries).
- E39/E40 use each source's validation rows for calibration; those sources also used validation for model selection.
- E40 pooling weights large files heavily (see above).

## 7. Prospective proposal
None. No model here merits a frozen specification; the one practical output is the cheap additive quantile regression as the baseline any Phase III NFL workload model must beat, plus the library for other agents.
