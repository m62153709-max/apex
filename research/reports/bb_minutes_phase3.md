# bb_minutes Phase III (BB-E19..E21). Unaudited; author statuses only.
Pre-registration: `research/reports/bb_minutes_phase3_prereg.md` (written before any test metric); frozen spec `labs/basketball/phase3/minutes/FROZEN.md`.
Test seasons 2025-2027 are previously examined seasons. Selection used validation 2023-24 only. n_variants_tried: ~33 participation
(BB-E19), ~60 minutes variants incl. 42 Kalman and 18 baseline grid configs. Not run: horizon experiment (BB-M4 / planned E22).

## Models (equations)
Participation: y_it ~ Bernoulli(p_it). Report-status class c in {unsubmitted, unlisted, Out, Doubtful, Questionable, Probable, Available}.
Hierarchy via beta-binomial empirical Bayes, chronological: eb_ic = (k_ic + tau p0_c)/(n_ic + tau), tau=6 (player i, class c; also
listed-any, back-to-back and team-Questionable rates), a plug-in for player/team random effects. Features: logit(eb), Kalman role state,
workload (minutes last 3/7 days, back-to-back), teammate vacancy, game script. Learner: boosted trees (900 trees, depth 7, lr 0.02), logloss,
penalised ML. Also `hb_glm`: class-interacted L2 logistic. Cost: minutes of CPU.
Role state: m_t = m_{t-1}+w, w~N(0, q(1+kappa*gap_days/7)); y_t = m_t + e, e~N(0,r) with innovation clipping at 2.5 sd; q=3, r=40, kappa=3 (MAE 4.955 vs best EW 5.016, validation).
Minutes (conditional on playing), z = logit(Y/60): mu0 = ridge(role state, workload, rest). Conservation slack b_g solves
sum_j p_j 60 sigmoid(logit(mu0_j/60)+b_g) = T (T = mean team minutes), i.e. a team-level logistic allocation over available players.
z | regime 1 ~ N(m_i, s_i^2); regime 2 (limited minutes) ~ N(m_i - e^d, (s_i e^c)^2) with weight pi_i = sigmoid(delta x). m_i = beta.x (logit mu0,
slack and interactions with role, |expected margin| and interactions, workload, status, ramp-up after missed games, Phase II vacancy features),
log s_i = gamma.x. Penalised ML (ridge 1e-4), L-BFGS with analytic gradient (checked against finite differences). Unconditional:
F(y) = (1-p) + p F_cond(y). Failure modes: candidate set omits unlisted newcomers; T ignores overtime; shared p errors propagate into slack.
Identifiability: slack is a function of mu0 and p, so beta on b is identified from cross-game variation in vacancy.

## Results (test 2025-27, primary minus comparator, negative better, date-clustered bootstrap 95% CI, 485 date clusters)
| id | metric | model levels | vs Phase II | vs strongest simple | min | status |
|---|---|---|---|---|---|---|
| BB-E19 p_play | log loss | hb_xgb 0.2047; Phase II xgb 0.2176; logit+absences 0.2819 | -0.0129 [-0.0143,-0.0116] | -0.0772 [-0.0836,-0.0714] | 0.005 | Preliminary |
| BB-E20 minutes, unconditional | quantile CRPS | mix 2.426; B2 2.455; Phase II boost 2.448 | -0.0216 [-0.0287,-0.0148] | -0.0290 [-0.0341,-0.0240] | 0.05 | Inconclusive |
| BB-E21 minutes, playing only | quantile CRPS | mix 3.164; B2 3.205 | n/a (not stored) | -0.0411 [-0.0520,-0.0290] | 0.05 | Inconclusive |
Phase II numbers use the corrected level weighting (the old BB-E15 headline 1.716 was mis-weighted). B2 = tuned ridge with EW/Kalman minutes, teammate absence, status,
rest/workload and 30-bin empirical residuals (validation plateau over 18 configs).

## Ablations (test, removal minus full; positive = component helps)
Unconditional / conditional CRPS: no slack +0.042 / +0.062; no mixture +0.022 / +0.039; no Phase II vacancy features +0.006 / +0.017; no workload +0.003 / +0.006;
no game script +0.003 / +0.005; homoskedastic +0.002 / +0.003. Participation: removing EB features +0.0019 log loss (below minimum); class-interacted logistic 0.2246 (+0.0199 worse than boosted).
Coverage of the 80% interval: unconditional 0.893 (mix) vs 0.889 (B2), conditional 0.816 vs 0.812. Conditional PIT deciles are mildly U-shaped / tail-light in both (last decile ~0.9 of uniform), i.e. tails are slightly heavy-light; not corrected.

## Negatives and caveats
- Holding Phase II's p_play fixed, the mixture is WORSE than Phase II's boosted minutes by 0.041 CRPS [0.032, 0.050] (mix_p2p 2.489 vs 2.448), and better than B2_p2p (2.513) by 0.024. The unconditional gain of E20 over the Phase II boost comes from the better participation model, not from the minutes structure. A parametric mean does not match boosted trees on the conditional mean.
- Conservation slack is the largest structural component, and beats Phase II vacancy features alone (validation), but the combined gain is far below the pre-registered 0.05; gains over a fairly tuned absence-aware baseline are 1-1.3% of CRPS.
- Participation gain is mostly workload/Kalman/teammate feature engineering inside a boosted learner (0.0129 vs Phase II), not the hierarchical EB shrinkage itself (0.0019). The structured logistic is worse than boosting.
- Horizon (6h/24h) report-revision model not run. No prospective plugin proposal: only participation (BB-E19) clears its minimum; if the auditor replicates it, propose replacing `fit_pplay` with `play.xgb_frame` + frozen config (needs workload and Kalman features at forecast time); minutes plugin unchanged.
- Holm over three primaries: E19 passes; E20/E21 fail the minimum regardless.
Reproduce: `uv run python -m labs.basketball.phase3.minutes.{features,play_oof,final_run predict,final_run save}`.
