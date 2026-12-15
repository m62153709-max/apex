# bb_ncaam Phase III: does NCAAM need a different mathematical structure than NBA models?

All status Preliminary/Inconclusive/Rejected (author). Unaudited. 2023-2027 are **previously examined seasons**; only the 2008-2010
out-of-era look is untouched, and it is backward-in-time (not prospective). Pre-registration: `research/reports/bb_ncaam_phase3_prereg.md`;
frozen spec hash in `labs/basketball/phase3/ncaam/FROZEN_HASHES.json` (`6cf10690...`). Code `labs/basketball/phase3/ncaam/`, state `STATE.md`,
numbers `data/processed/basketball_p3/ncaam/analysis.txt`. Saved: BB-E49..E58 (E57 holdout), hypotheses `research/hypotheses/phase3_bb_ncaam.json` (BB-H49..H57).
Scope reduction: possession model tuned with 9 trials (machine load), no E-series for home/travel beyond the hca-state ablation (E55) and the regime mixture inside E51.
`n_variants_tried` = 669 (elo 360 + kf 240 + kfp 9 + rho_c 6 trials; 52 validation engine-head cells; 2 hybrid fits). Selection data: seasons 2011-2022 only (rolling origin 2017-2022).

## Data
ESPN-derived NCAAM (CC-BY-4.0): Phase I table 2011-2027 (96,517 completed games; 24,535 eligible in test, same population as BB-E06/E07);
player box scores 2011-2027 fetched for roster continuity (new); 2005-2010 team box/schedules (holdout: 15,634 eligible games 2008-10). No ESPN
box-score possessions were scraped beyond these files. Heterogeneity facts: margin sd rises from 15.2 (2011) to 18.4 (2026) and 21.8 in the partial 2027
(early-season mismatches); returning-minutes share (first 3 games) fell from 0.51 (2013) to 0.30 (2026-27).

## Models (equations)
**Baseline B, `elo_tuned`.** d = r_h - r_a + hca*(f_n if neutral); p = 1/(1+10^(-d/400)); r_h += (k + k0/(gp+1)) kn^{nonconf} mult (y-p),
mult = (min(|m|,cap)+c0)^beta / (7.5+0.006 d_win); season boundary r <- cbar_conf + carry (r - cbar_conf); new teams 1500-new. 10 parameters, 360 trials.
Best: k=19.8, k0=10.5, carry=0.64, new=72, cap=46, beta=0.97, c0=2.6, kn=1.32, f_n=0 (hca absorbed by the head; boundary value). Followed by the same MLE head as the challenger.
**Challenger `kf` (hierarchical dynamic strength).** State x=(theta_1..theta_n, h): theta_t strength in points, h home advantage.
Observation y_g = theta_h - theta_a + hc_g h + e_g, e_g ~ N(0, s^2 (1 + k (mu_g/10)^2)), innovation clipped to +-c (garbage-time compression).
Season prior: x_0 = A x_prev, A = rho I + (1-rho) W (W averages over the *new* conference members), Cov_0 = A S_prev A' + tau_u^2 I + tau_c^2 B (B_ij=1 same conference): a conference hyperprior with partial pooling;
new teams mean -new_off, variance v_new. Within season: diag += q per calendar day, h += q_h (random walk). All games of a date are predicted, then updated jointly (batch Kalman, full covariance, exact for the Gaussian model).
Best (obj 0.52745): rho=0.687, tau_u=4.64, tau_c=0.42, q=2.8e-4, q_h=1.5e-4, s=10.8, k=0.062, c=22.1, new_off=10.6, v_new=121. Cost O(n^2 m) per date, ~1 s/season; failure modes: Gaussian errors, global level unidentified (re-centred), diagonal drift only.
**`kfc`**: rho_t = rho + 0.5 (f_prev,t - mean f), applied as a mean shift after the team's 3rd game (f from the first 3 games, known before game 4).
**`kfp` (possession)**: x=(o_1..o_n, d_1..d_n, h, L); 100 pts_h/poss = L + o_h + d_a + hc h/2 + e, same for away; separate pace block poss = Lp + p_h + p_a + e_p; same hierarchical season prior per block;
margin mean = pace_hat (o_h + d_a - o_a - d_h + hc h)/100, variance by delta method. ~12 s/season (N~800 states).
**Heads** (walk-forward MLE, all engines): Y = a + b mu + s_i eps, log s_i = g0 + g.x_i, x = (gap^2, early=1/(1+min gp), neutral, conf, sqrt state var); eps Gaussian (G), Student-t with estimated nu (T), or two-component Gaussian scale mixture with mismatch-dependent weight (M).
P(win)=P(Y>0). Estimation by L-BFGS on all earlier seasons (>=2013); discrete scores use integer-bin probabilities; CRPS by numeric integration.
Priors: hyper-parameters are tuned (empirical Bayes) on rolling-origin log loss, not sampled; no MCMC.

## Results, test 2023-2027 (n=24,535), log loss; deltas are primary minus baseline, date-clustered bootstrap
| model | log loss | vs Phase I logit_full | vs tuned Elo |
|---|--:|---|---|
| phase1 elo_mov | 0.53633 | +0.0072 [+0.0056,+0.0087] | +0.0007 [-0.0002,+0.0017] |
| elo_tuned (strong simple) | 0.53560 | +0.0064 [+0.0050,+0.0078] | 0 |
| phase1 logit_full (best APEX) | 0.52918 | 0 | -0.0064 [-0.0078,-0.0050] |
| kf_G0 (frozen primary) | 0.52806 | -0.0011 [-0.0023,+0.0001] | -0.0075 [-0.0093,-0.0058] |
| kf_T1v | 0.52827 | -0.0009 [-0.0020,+0.0002] | -0.0073 |
| kfc_G0 (continuity) | 0.52787 | -0.0013 [-0.0025,-0.0001] | -0.0077 |
| kfp_G0 (possession, 9 trials) | 0.52861 | -0.0006 [-0.0017,+0.0005] | -0.0070 |
| Phase I features + kf margin | 0.52774 | -0.0014 [-0.0022,-0.0007] | -0.0079 |
Validation 2020-22: elo_tuned 0.5416, kf 0.5346, phase1 logit_full 0.5356. Out-of-era holdout 2008-10 (n=15,634, one look): kf 0.50594, Phase I logit (refit in window) 0.50884 (-0.0029 [-0.0049,-0.0010]), tuned Elo 0.51461 (-0.0087 [-0.0113,-0.0060]).
Margin CRPS (pts): Phase I ridge 6.5028; kf_G0 6.4990; kf heteroscedastic Gaussian 6.4952; kf_T1v 6.4972; mixture 6.4970; kfc_T1v 6.4949 (best, -0.0079 [-0.0195,+0.0037] vs ridge); tuned Elo + het head 6.5937. 95% coverage: Gaussian 0.940, t 0.945. All gains are far below the pre-registered 0.05.

**Verdict.** Versus the strongest simple model the hierarchical filter is clearly better (-0.0075, CI far from 0, replicated out-of-era). Versus the best APEX model (Phase I feature logit) the gain is -0.0011 [-0.0023,+0.0001], below the 0.002 minimum: **Inconclusive**. Phase I's feature set already encodes much of what the filter exploits.
Per-season (kf vs elo_tuned): -0.0046, -0.0086, -0.0067, -0.0082, -0.0140 (2023..2027 partial).

## What the structure does and does not need (ablations, same parameters, test log loss; kf_G0 = 0.52806)
- Conference hyperprior / shrink to conference mean vs league mean: removing it costs +0.0069 (0.53492). The one component that matters strongly.
- Within-season dynamics: static strengths 0.52806 (identical). Tuned drift is tiny (q=2.8e-4): NCAAM strength is nearly constant within a season.
- Home-advantage state (frozen h) 0.52805; clipping off 0.52805; homogeneous noise 0.52820. Negligible.
- Heavy tails / mixture / heteroscedastic heads: no gain in win probability (T1v +0.0002 worse); small CRPS gain (-0.004). Mismatch-regime mixture (M1) = t.
- Roster continuity: -0.0002 (below minimum), though the continuity feature is the only available roster signal and was only used as a mean shift after game 3.
- Possession model: no gain over margin filter at this tuning budget.
## Extremes and subgroups (test)
Games with favourite >=95% carry only about 1.7% of kf's total log loss; 50-80% games carry ~83%. The 95%+ bins are well calibrated (kf: 0.9656 pred vs 0.9673 obs; 0.9913 vs 0.9908; Phase I under-confident by +0.3 to +0.6 points; T1v over-confident-in-the-other-direction: freq above pred by 0.7-1.0 points). The premise that extremes dominate log loss does not hold here.
Log loss by group (Phase I logit / tuned Elo / kf): non-conference 0.4743/0.4817/0.4702; conference 0.5678/0.5735/0.5687 (Phase I slightly better in conference play); neutral 0.6033/0.6180/0.6014; min games <=5: 0.4633/0.4713/0.4576, 6-10: 0.4998/0.5058/0.4979, >10: 0.5589/0.5649/0.5595; season 2027 partial 0.4768/0.4813/0.4673. The filter's gain is concentrated in non-conference and data-poor (early-season) games (-0.004 to -0.006 vs Phase I), exactly where cross-conference pooling and priors matter, and is absent in conference play.
Calibration tables: `analysis.txt` (extremes for four models).

## Answer to the research question
NCAAM benefits from a different *prior structure* (conference hyperprior with cross-conference identification through non-conference games, strong season-to-season shrinkage rho~0.69), not from different noise structure: margin errors are near-Gaussian once scale is conditioned, dynamics within a season are negligible, and extreme-probability calibration is not a problem. Gains over a competent feature logit are small (~0.001-0.003 log loss).

## Limitations / negatives
No injury, transfer-roster or schedule-strength beyond the data; continuity from box scores only. Possession model under-tuned (9 vs 240 trials; ~12 s per season-run on shared machine). Phase I baselines were tuned on the seen seasons; filter hyper-parameters on 2017-22 only. ESPN neutral flags sparse pre-2011. 2027 is partial. No full travel/distance model for NCAAM was built (neutral/home only). apex.scoring was not re-run end to end by me (interrupted); tables here come from saved predictions via apex.metrics.

## Prospective proposal
Warranted only as a low-risk candidate: `ncaam-v3.0-kf` = kf_G0 win probability with kf_T1v-style margin distribution, to run alongside `ncaam-v2.0` in the plugin (not modified by me). Expected gain ~0.001 log loss vs v2.0, undetectable prospectively (sd of per-game difference 0.087 => ~7,500 games for 0.003); useful mainly for the early-season / non-conference slate where the gain was 0.004-0.006. Needs independent audit and director approval first; nothing was written to plugin or ledger.

## Reproduce
`uv run python -m labs.basketball.phase3.ncaam.{acquire,continuity,holdout_data}`, `tune elo 120 240`, `tune kf 120 72`, `tune_ext`, `tune_kfp`, `signals elo kf`, `ablate_sig`, `run_val`, `run_test`, `analysis`, `run_holdout`.
