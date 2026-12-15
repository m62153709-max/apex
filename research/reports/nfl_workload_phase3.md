# NFL workload Phase III (NFL-E22..E31)

Pre-registration: `research/reports/nfl_workload_phase3_prereg.md` (written before any test metric). Code `labs/football/phase3/workload/`; intermediates `data/processed/football_p3/workload/`; experiment records `research/experiments/NFL-E22..E31.json`; numbers below are copied from those records and `final_results.json`. All statuses are author statuses (Inconclusive/Rejected/Preliminary); none audited. Test seasons 2022-2026 are previously examined; selection used 2018-2021 only. 2026 week 14 is excluded (frozen raw files lack week-14 snaps, 402 rows mislabelled did-not-play). Leakage test: permuting every outcome after 2023-10-01 changes no earlier state, team or row feature (`leak_test.json`). n_variants_tried = 428 (421 baseline validation evaluations across the seven tunings, 2 structural validation configs, 5 test ablations). Phase II scores are RESCORED with the corrected quantile level weights (their saved losses used the old weights, hence different magnitudes).

## Result in one paragraph
The structural simulator is NOT better than a strongly tuned simple baseline for most targets, and it does not beat the Phase II qgb/mc primaries (which keep an edge of 0.5-2.3%). It improves pass attempts (E28, -1.4%, Holm-adjusted p=0.028, the only primary clearing the 1% minimum), is nominally better on targets (-0.5%, below the 1% minimum), and is worse than tuned on carries (+1.0%) and rush yards (+0.7%). The Phase II baselines were weak: retuning (E22) removes 0.0025 of 0.373 standardised CRPS (0.7%), most of the Phase II primaries' advantage over their own baseline is therefore real but smaller than it looked. Ablations show that simulated availability/redistribution and the limited-role regime carry the structural gains. Dependence (E31) is the clearest positive.

## Experiments (test, conditional on playing, quantile CRPS; structural minus tuned unless stated; 95% CI clustered by date and game, wider kept)
| ID | target | n | p2base | p2prim | tuned | structural | struct - tuned [CI] | min | status |
|---|---|---|---|---|---|---|---|---|---|
| E22 | tuned vs p2base (standardised, 7 stats stacked) | 83841 | 0.3734 | 0.3676 | 0.3708 | | -0.0025 [-0.0031,-0.0020] vs p2base | -0.0037 | Inconclusive |
| E23 | targets | 19983 | 1.2460 | 1.2226 | 1.2348 | 1.2292 | -0.0056 [-0.0196,+0.0112] | -0.0123 | Inconclusive |
| E24 | receptions | 19983 | 0.9549 | 0.9417 | 0.9505 | 0.9508 | +0.0004 [-0.0094,+0.0118] | -0.0095 | Rejected |
| E25 | receiving yards | 19983 | 12.487 | 12.314 | 12.428 | 12.445 | +0.0167 [-0.0772,+0.1301] | -0.124 | Rejected |
| E26 | carries | 9337 | 2.0836 | 2.0581 | 2.0552 | 2.0755 | +0.0203 [-0.0019,+0.0446] | -0.0206 | Rejected |
| E27 | rush yards | 9337 | 12.197 | 12.062 | 12.098 | 12.180 | +0.0821 [-0.0065,+0.1743] | -0.121 | Rejected |
| E28 | pass attempts | 2609 | 4.8165 | 4.7160 | 4.8042 | 4.7388 | -0.0654 [-0.1095,-0.0223] | -0.0480 | Preliminary |
| E29 | pass yards | 2609 | 41.644 | 40.457 | 41.381 | 41.387 | +0.0058 [-0.4358,+0.4472] | -0.414 | Rejected |
| E30 | unconditional mixture, 5 receiver/rusher stats (standardised) | 103174 | | | 0.2975 | 0.2975 | -0.0001 [-0.0019,+0.0021] | -0.0030 | Inconclusive |
| E31 | joint exceedance log loss vs independent | 31644 | | | | | -0.0677 [-0.0736,-0.0612] | -0.0030 | Preliminary |
Structural minus Phase II primary (CRPS): targets +0.0066, receptions +0.0091 [+0.0006,+0.0194], rec yds +0.131 [+0.047,+0.235], carries +0.017, rush yds +0.118 [+0.026,+0.219], pass att +0.023, pass yds +0.929 [+0.553,+1.302]. Structural minus Phase II baseline: all negative or not significant except targets -0.0169 [-0.0310,-0.0001] and pass attempts -0.0777 [-0.1257,-0.0295]. Holm over the seven conditional primaries: pass_att 0.028, carries 0.44, rush_yds 0.44, others 1.0.
E22 per-stat raw CRPS, tuned minus Phase II baseline: targets -0.0113, receptions -0.0044, rec yds -0.059, carries -0.028, rush yds -0.099, pass att -0.012, pass yds -0.263. Tuned half-lives (games): targets 3, rec 3, rec yds 3, carries 1.5, rush yds 1.5, pass att 24, pass yds 32. The Phase II values (2, 2, 2, 2, 2, 8, 8) were edges; the new optimum for carries/rush sits at 1.5 (interior of the 1..48 grid) and for pass at 24-32 (interior up to 48). Still on an edge: k=10 (lowest) for rush yds and pass yds, rate half-life 24 (largest allowed) for several.
Count log score (structural pmf minus negative binomial around the tuned mean, lower better): targets -0.0126 [-0.0216,-0.0021]; receptions +0.0008 [-0.0069,+0.0096]; carries -0.0375 [-0.0547,-0.0207]; pass attempts -0.411 [-0.482,-0.343]. The simulated pmfs are sharper and better calibrated in log score than negative binomials (pass attempts: because volume is a script-conditional distribution), even where quantile CRPS gains are small.
Coverage (50%/90%): structural targets 0.685/0.958, receptions 0.713/0.961, carries 0.639/0.946 (too wide for counts), receiving yds 0.609/0.935, rush 0.547/0.905, pass att 0.536/0.904, pass yds 0.546/0.920; tuned 0.638/0.950, 0.682/0.954, 0.590/0.934, 0.611/0.932, 0.550/0.914, 0.523/0.898, 0.504/0.897. PIT deciles (structural) for pass attempts 0.10,0.12,0.10,0.10,0.08,0.12,0.10,0.11,0.10,0.08 (flat); receiving yards 0.04,0.08,0.10,0.12,0.10,0.16,0.11,0.10,0.09,0.09 (low tail too thin: the 0 and 1 yard receiver games are under-predicted).

## Ablations (test, structural minus ablated variant, negative = component helps; ablation applied at simulation time, fits unchanged)
| stat | no availability (everyone plays) | no limited-role regime | no QB effect | no script noise | frailty on (sf=.15) |
|---|---|---|---|---|---|
| targets | -0.034 | -0.060 | -0.002 | -0.001 | 0.000 |
| receptions | -0.019 | -0.032 | -0.001 | 0.000 | 0.000 |
| rec yds | -0.195 | -0.366 | -0.009 | -0.004 | -0.002 |
| carries | -0.189 | -0.211 | +0.003 | +0.004 | 0.000 |
| rush yds | -0.609 | -0.739 | -0.005 | -0.018 | -0.004 |
| pass att | -0.007 | +0.005 | +0.007 | -0.086 | 0.000 |
| pass yds | -0.365 | -0.089 | -0.053 | -0.160 | -0.279 |
Simulating teammate availability and the limited-role regime (which together make shares sum to one and redistribute mass) is worth 2-5% of CRPS; QB effects and weather are worth under 0.2%; team-volume noise matters for pass volume (-1.8%); frailty (sf>0) hurts or is neutral (frozen off on validation: pass yds 43.78 vs 44.12). Catching these is not an improvement over a tuned baseline that already renormalises shares for absences, because the baseline contains the first-order redistribution.

## Mathematics
Team volume: V_att ~ Poisson(mu_a exp(s_a z_a - s_a^2/2)), V_car likewise with corr(z_a,z_c)=rho (estimated -0.40, s_a~0.16, s_c~0.19), log mu = Poisson-ridge regression on log EW own/opponent-allowance volumes, margin, margin^2, home, dome, wind, cold, points, QB change/out; T ~ Binomial(V_att, tau=0.98).
Shares: for available players j (A_j ~ Bernoulli(p_j), p from the Phase II xgboost p(play)), s_j = x_j beta + g lim_j, lim_j ~ Bernoulli(q_j), pi_j = exp(s_j)/(sum_k A_k exp(s_k) + exp(th0 + th1 vac)); n | T ~ DM(T; kappa pi) (kappa_tgt ~73, kappa_car ~20). beta by penalised multinomial likelihood (L-BFGS); features log shares at half-lives 1..32, snap share, position, depth. Conditional on i playing: A_i=1 in the denominator.
Receptions: rec ~ Binomial(n, p~Beta(kappa_c p, kappa_c(1-p))), logit p = a logit(shrunk catch rate (n_rec+k p_pos)/(n_tgt+k)) + b QB-rel + weather (kappa_c~115). Yards: sum of rec iid draws from p0(y) exp(theta y)/Z with theta set so the mean equals the ridge-adjusted shrunk player mean (league per-play pmf from play-by-play, walk-forward). QB: att = Binomial(V_att, empirical starter share), completions Beta-binomial (kappa~237), yards tilted per completion. Cost: about 1.5 minutes per season of 1200 simulations per team-game, memory under 1 GB. Failure modes: new arrivals without recent snaps are not candidates; iid yards per event misses boom/bust players; separate marginals for QB and receivers.
Dynamic ability: discounted counts with games-played half-lives (3, 24 or 32) and an offseason retention factor in the grid (0.5 or 1) acting as exponential-forgetting filter with regression to the position prior.

## Skipped / limitations
Not done: precipitation, receiver x QB interaction, hierarchical team-specific weather coefficients, snaps (E19) target, a refit of p(play) (Phase II reused), per-player heavy-tail mixtures, a prospective plugin (not warranted: no primary clears the minimum against the strong tuned baseline except pass attempts, which is still behind Phase II's blend by 0.023). Grid edges remain for k (rush/pass yards) and rate half-life.

## Prospective proposal
None for the structural yards or receiver models. Pass attempts (E28) is the only candidate (-1.4% vs tuned, Holm p=0.028, but +0.5% worse than Phase II's blend). A proposal would need an auditor replication first; E31 suggests keeping the simulator only for joint/dependence outputs once audited.
