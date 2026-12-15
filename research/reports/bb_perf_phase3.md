# bb_perf Phase III: structured NBA player performance models (BB-E29..E33)

Unaudited, author status Inconclusive for all five. Pre-registration `research/reports/bb_perf_phase3_prereg.md` (with Amendment 1),
frozen spec `labs/basketball/phase3/perf/FROZEN.md`. Test seasons 2025-2027 were previously examined; 2027 is partial. Selection used
validation 2023-2024 only. n_variants_tried = 31 (7 variants x 2 stats of ablations + usage_raw + 5 stats x full/simple + decomposition
choices + copula/independence). Multiplicity: Holm over the 5 primaries changes nothing, since none reaches its minimum.

## Bottom line
Structure helps clearly in one place: points as attempts x Beta-Binomial makes (-0.032 conditional, -0.016 unconditional CRPS vs the strong
simple model on 2025-27), but that is below the pre-registered 0.02 unconditional minimum. For rebounds, assists, 3PA and 3PM the structured
filter is within 0.0001 to 0.0024 CRPS of both baselines (tiny and below every minimum). No plugin proposal is warranted.

## Models (equations)
Conditional on playing m minutes. Context factor f = exp(x'b): home, rest-0, playoff, log opponent allowance, log opp pace, expected team points,
|expected margin|, and log r_i with r_i = (w_i + sum_{j!=i} w_j) / (w_i + sum_{j!=i} q_j w_j), w = expected minutes x usage per minute, q = pre-game
availability prior (usage shares of available players sum to one; rho is the coefficient on log r). b by Poisson regression with offset
log(m x lambda_hat), iterated twice with f entering the filter exposure.
Ability: y_t ~ Poisson(m_t f_t lam_t), lam_t ~ Gamma(S1,S2) local level. Update S1 += y, S2 += m f; then
S1 <- d S1 + (1-d) nu mu_g, S2 <- d S2 + (1-d) nu (role pooling to group mean mu_g, group = position x minute tier, empirical Bayes); new season:
S <- d_off S; debut prior S1 = c0 mu_g, S2 = c0. Drift is estimated: d (per played game), d_off, nu, c0 by maximum NB likelihood on the training
window (Nelder-Mead). Fitted d about 0.97 (memory about 32 games), d_off 0.32-0.54, nu 7-60 minutes: weak pooling, strong forgetting. The implied
log-rate drift variance per game is (1/d - 1)/S1.
Predictive: y ~ NB(mean m f S1/S2, phi_i), 1/phi = NB size. phi_i = (sum_t w_t e_t + n0 phi_g)/(sum_t w_t + n0), discounted method-of-moments
excess e = ((y-mu)^2-mu)/mu^2 (player-specific dispersion; n0, delta_phi fitted).
Decomposition: FTA, 2PA, 3PA ~ same filter; makes | attempts ~ BetaBin with Beta(S1, S2-S1) filtered state (d about 0.99-0.998, strongly shrunk);
points = FT + 2(2P) + 3(3P), conditionally independent given minutes, convolved by FFT over 15 minute nodes.
Unconditional: p = p_play x mixture over minute nodes + (1-p_play) delta_0, with Phase II p_play and GBM minute nodes shared by every model.
Copula: z = Phi^-1(randomized PIT) on conditional marginals, corr from 2023; sample participation per draw, 300 draws (antithetic), CRPS by
independent-pair estimator. Cost: one stat fit about 10-40 s (up to 100 s on the loaded machine), memory under 2 GB; failure modes: sampling noise in
PRA, conditional independence of attempt components, mean-reverting filters lag role changes.

## Test results (2025-2027 pooled, unconditional CRPS; lower better)
| stat | structured | strong simple | Phase II boost | primary - simple [95% CI] | - boost |
|---|---|---|---|---|---|
| pts (decomp) | 2.0683 | 2.0841 | 2.0876 | -0.0159 [-0.0179,-0.0137] | -0.0193 |
| reb | 0.8592 | 0.8595 | 0.8591 | -0.0004 [-0.0007,-0.0001] | +0.0001 |
| ast | 0.5765 | 0.5778 | 0.5772 | -0.0013 [-0.0017,-0.0010] | -0.0007 |
| fg3a | 0.6804 | 0.6828 | 0.6813 | -0.0024 [-0.0029,-0.0019] | -0.0009 |
| fg3m (decomp) | 0.3686 | 0.3698 | 0.3688 | -0.0012 [-0.0016,-0.0008] | -0.0002 |
Conditional on playing at true minutes (CRPS): pts decomp 2.5768, direct 2.5967, simple 2.6085, Phase II boost 2.6181; reb 1.0942 / 1.0946 / 1.0938;
ast 0.8128 / 0.8144 / 0.8130; fg3a 0.8731 / 0.8770 / 0.8731; fg3m decomp 0.5323, direct 0.5345, simple 0.5345, boost 0.5325.
Log score (unconditional) points: decomp 1.8883 vs simple 1.9291 vs boost 1.9306. The "Phase II boost" is re-derived walk-forward with the Phase II code.
## Joint PRA (CRPS, sample based, 2025/26/27)
copula 2.8445 / 2.7999 / 2.7065; independent 2.8595 / 2.8118 / 2.7185; Phase II direct total 2.8527 / 2.8121 / 2.7269; Phase II shared-minutes gamma
2.8568 / 2.8168 / 2.7292. Correlation recovery (2025, played rows, pts-3PM): observed 0.67, copula 0.59, independent 0.34; copula recovers most but
understates pts-ast (0.50 vs 0.51 ok) and pts-3PM. Coverage and PIT histograms are stored in `scored_<season>.pkl` (not tabulated here).
## Ablations (validation, 2023 / 2024; pts and ast only)
Conditional pts CRPS: full 2.6141 / 2.5645; no dynamics 2.7566 / 2.6994; no pooling 2.6217 / 2.5724; no opponent-pace-environment 2.6194 / 2.5742;
no usage 2.6250 / 2.5724; global dispersion 2.6172 / 2.5680; raw vacancy instead of structural usage 2.6107 / 2.5630. Assists conditional: full 0.7945 / 0.8127;
no dynamics 0.8277 / 0.8591; others within 0.002. Dynamics is the only component that matters materially; pooling, opponent, usage and player
dispersion each give a few thousandths; player-specific dispersion is nearly neutral. Raw vacancy features were as good as the structural usage ratio.
## Negatives and limitations
Reb, ast, 3PA, 3PM show no useful gain; minimum effects not reached anywhere. Phase II baselines were refit each season like mine. Phase II minutes and p_play
are shared, so gains are on the rate/dispersion side only. Test seasons seen; no audit; PRA experiment not saved (sample pmf only). Next: independent
audit; if pursued, jointly model attempts dependence (shared game factor) and richer minutes-conditional structure.
