# NFL team-level Phase III (workstream nfl_team), 2026-12-15. Unaudited. Pre-registration: nfl_team_phase3_prereg.md
All numbers from `data/processed/football_p3/final_results.json` and saved experiments NFL-E32..E37, E39. Test = 2022-2026 (previously examined seasons), one run, parameters frozen at 2006-2017 fits. Season-week clustered bootstrap (4000). Market data never used. n_variants_tried = 32.

## Models (equations)
State space (Kalman, points scale): states o_T (offence ex-QB), d_T (defence, +good), q_Q (QB), mu (league points), hfa.
margin = hfa*home + (o_h+d_h+q_h) - (o_a+d_a+q_a) + e_m; total = 2mu + sum_teams(o - d + q) + e_t; e_m~N(0,12.7^2), e_t~N(0,12.9^2).
Dynamics: random walk sd sw_t=0.33 (team), sw_q=0.26 (QB) per week elapsed; offseason x<-rho x, var += ss^2 (rho_t=0.59, rho_q=0.90, ss_t=1.78, ss_q=0.86).
New team N(0,2.9^2); new QB N(a0 + a1*f(draft pick), 1.98^2), a0=-1.0, a1=2.1. Estimation: type-II ML (prequential Gaussian likelihood of margin,total), L-BFGS-B on log/logit parameters, 2006-2017; ~2 s/pass, ~250 active states, O(n^2) per update. Identifiability: o vs q split comes only from QB changes (priors do the rest). Failure: Gaussian scores, constant noise, no in-season hfa/personnel.
QB uncertainty: P(last starter starts)=sigmoid(w.f), P(prior starter | change)=0.49, else replacement prior; predictive = mixture (conditional-on-starter vs unconditional distinction explicit).
EPA variant: extra observation x_i = kappa(o_i - d_j + q_i)+e, kappa=0.35, sd 11.1.
Compound score: points = 6 N_td + XP + 3 N_fg + 2 safety, N_td NegBin, N_fg Poisson, shared lognormal pace factor, ML on score pairs (collapsed to Poisson, no shared factor, only 30 optimiser iterations, last 6 seasons: likely under-fitted, treat as negative for this implementation).
Environment: ridge on filter residuals (rest, travel, tz; dome, wind, cold, hot, gust, temp, short rest, division; home-team random effect on total), penalties from validation walk-forward (observed, not forecast, weather).
Baselines: Elo_wide (QB-aware, MOV multiplier, draft QB prior, 654 evaluations, tuned 2008-2017; draft and hfa_lr at natural 0, qb_hl flat to 2000), Phase II qbelo_tuned (E10), Phase I elo_qb (E04), logit_full (E02), ridge margin/total (E05/E06).

## Test results (n=1341 non-tie games, 1345 for margin/total)
| comparison | metric | diff [95% CI] | MDE 80% | status |
|---|---|---|---|---|
| E32 elo_wide - qbelo_tuned | win log loss | -0.0016 [-0.0083,+0.0049] | 0.009 | Inconclusive |
| E33 ssm - elo_wide (P1) | win log loss | +0.0059 [-0.0022,+0.0143] | 0.012 | Rejected |
| ssm - qbelo_tuned / elo_qb | win log loss | +0.0042 / +0.0068 | 0.013 | no gain |
| E33 ablation: no QB state - full | win log loss | +0.0051 [+0.0007,+0.0095] | | QB state helps |
| E35 ssm - ridge margin (P2) | margin CRPS | +0.078 [+0.018,+0.137] | 0.085 | Rejected (worse) |
| E36 discrete - Gaussian (P3) | margin log score | +0.0049 [-0.014,+0.023] | 0.027 | Rejected |
| E36 discrete - Gaussian | margin CRPS | +0.124 [+0.096,+0.152] | | worse |
| E36 key-number reweight - Gaussian | margin log score | -0.127 [-0.155,-0.098] | 0.041 | gain (lattice structure, Phase I finding, via empirical reweighting not compound model) |
| E37 env - ssm (P4) | total CRPS | -0.0499 [-0.0904,-0.0110] | 0.057 | Inconclusive (misses -0.05 by 0.0001; observed weather) |
| E39 EPA - points-only | win log loss | -0.0016 [-0.0036,+0.0006] | 0.003 | Inconclusive |
| E34 ssm_cf - elo_cf (honest QB) | win log loss | +0.0031 [-0.0039,+0.0105] | 0.010 | Rejected |
| E34 cost of unknown starter: ssm / Elo | win log loss | +0.0036 / +0.0064 | | oracle starter flatters both |
Level: win log loss test elo_wide 0.6248, qbelo_tuned 0.6264, elo_qb 0.6239, logit_full 0.6194, ssm 0.6307, ssm_epa 0.6291. Margin CRPS ssm 7.138, ridge 7.060. Holm over P1-P4: none clears its minimum.
MDE: with ~1340 games the 80%-power detectable win log-loss gain is about 0.012, i.e. 2-3x the pre-registered 0.004; margin CRPS about 0.085. Single NFL season (~270 games) detects only ~0.027.
Calibration (test): Gaussian margin coverage 50/80/95 = 0.58/0.82/0.97 (slightly wide at 50), totals 0.54/0.83/0.96; compound model far too wide (0.65/0.89/0.99). P(|m|=3) observed 0.155, Gaussian 0.054, reweighted 0.144; P(|m|=7) 0.080 vs 0.049/0.092.
Pre-window 2003-2005 (one look, 801 games, QB-less Elo as baseline since QB logs absent): SSM-Elo win log loss -0.0010 [-0.0085,+0.0070] (Inconclusive); margin CRPS vs constant -0.609 [-0.78,-0.44].

## Interpretation
Dynamic off/def/QB state space is a coherent, uncertainty-aware model, but it does not beat a properly wide-tuned QB-Elo on win probability, and is worse than the Phase II ridge on margin CRPS (it uses no rest/weather/EPA-ridge features). The QB latent matters (ablation). The honest-QB test shows the oracle starter field flatters backtests by 0.004-0.006 log loss. Compound-score model: negative as implemented. Environment: borderline, with observed weather only. No prospective proposal is warranted; the one robust useful finding is key-number reweighting of margin distributions (worth testing as a recalibration of the shipped margin model, needs audit).
Not done: E38 (OL / pass-rush interactions), season Monte Carlo (E40), split off/def dynamics, refit through 2021, pass/rush EPA split, forecast (vs observed) weather.
Files: labs/football/phase3/team/ (STATE.md), research/hypotheses/phase3_nfl_team.json.
