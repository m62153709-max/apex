# NFL Phase IV pre-registration (written before any test-period or out-of-era metric)

Date 2026-12-15, author Football Research Agent. Protocol: PROTOCOL_PHASE4.md (binding), PROTOCOL_PHASE3.md, PROTOCOL_HOLDOUT.md.
Code `labs/football/phase4/player/`; intermediates `data/processed/football_p4/`; experiment ids NFL-E42 and up (E38 and E40 are the
Phase III gaps; E40 is attempted separately and labelled as such). Statuses are author statuses only. Test seasons 2022-2026 are L0 (seen) seasons:
nothing computed on them can be called Validated.

Selection data for every tuned quantity: 2018-2021 (validation), training 2013 to season-1 (walk-forward). No test number was computed before this
file was written; validation numbers used for selection are in `data/processed/football_p4/{ctx_config,opp_config}.json` and `tune.log`.

## Workstream 1: information quality (NFL-E42..E49)
Question: with a baseline that has the SAME game-context information as the Phase III structural simulator, does the simulator still win?
Baseline "ctx" (strongest simple model): Phase III tuned recipe (shrunk rate x share x team volume) with (a) team volume from a Poisson
regression on EW own/allowed volumes + Elo margin, margin^2, pre-game points for/against, home, dome, wind, cold, wind x outdoor, QB change, QB out
(identical to the simulator's `volx` plus own/allowed target volume); (b) a ridge-Poisson multiplicative correction of the player mean with
script, weather, QB, status (report/practice), role (depth, snap-share states), teammate-absence (vacated target/carry share), rest groups,
position interactions. Four candidate recipes M0 (Phase III tuned), M1 (a), M2 (a+b), M3 (b only) were compared on 2018-2021 and the winner
per stat frozen (`ctx_config.json`, coordinate descent over half-life, form, beta, volume ridge, k, rate half-life, offseason retention, by-position
bins; corrector ridge alpha and feature set full/small by grid, edges reported). Quantiles via the same walk-forward empirical bins as Phase II/III.
Challenger: the frozen Phase III structural simulator `sim_final_2022..2026` (sf=0), nothing refit.
Primaries (7 stats, conditional on playing, quantile CRPS with `apex.metrics` level weights, test 2022-2026, same rows as NFL-E23..E29):
 P1 (per stat): structural minus ctx baseline. Minimum effect: 1% of ctx CRPS. Family = 7 stats, Holm.
 P2 (per stat): ctx minus Phase III tuned baseline (value of information given to a simple model). Minimum 1%. Holm over 7.
Reported not primary: ctx vs Phase II primary (qgb/mc), vs Phase II baseline.
Intervals: paired bootstrap clustered by date and by game, the wider is kept.
Ablations (marginal value, descriptive, on validation and on test, ctx minus ctx-with-group-removed; negative = group helps):
script (Elo margin, margin^2, pre-game points, margin x position), weather (home, dome, wind, cold, wind x outdoor), QB (change, out), status
(injury status/practice), role (depth chart, snap-share/state), absence (teammate vacated shares), rest, context team volume (replaced by EW volume).
Information-timing and upper-bound variants (descriptive): realised inactive set (all candidate teammates who did not play, i.e. the gameday inactive list instead
of the Friday report), realised final margin and total (what a perfect game-script forecast would add), forecast-like weather noise (wind sd 3 mph,
10% flipped cold flag, per game; simulated noise, NOT archived forecasts, because archived NWS forecasts are not in the repo).

## Workstream 2: opponent-adjusted performance (NFL-E50)
ctx baseline plus opponent defence-vs-position factors: per defence EW (half-life 8 or 16 games, offseason retention 0.5) targets share to WR/TE/RB, yards per target,
catch rate, RB yards per carry, pass yards per attempt, completion rate, each as log ratio to league (2013-2017) shrunk with k games-equivalent in {2,4,8,16,32,64}
or unshrunk ("raw" k=0), stat-specific subset (`oppadj.STAT_FEATS`); position-interaction variant. Half-life and k chosen on 2018-2021 (`opp_config.json`).
Primary (7 stats, Holm): shrunk-opponent ctx minus ctx without opponent factors; minimum 0.5% of ctx CRPS. Secondary: raw vs shrunk (shrinkage value), position interactions.
Not done: opponent-adjusted player history (needs a joint player x defence latent model), OL/pass-rush data (not available), E38.

## Workstream 3: within-game dependence (NFL-E51..E52)
Marginals fixed (structural simulator's 39 quantiles, conditional on playing). Candidates for the joint of a pair: independence, Gaussian copula (pair-type correlation fitted walk-forward
by maximum likelihood on the 4-cell median-exceedance table of earlier seasons), two-component Gaussian-copula mixture (same fitting), and where the simulator saved joints
(pair types rec x rec yards, carries x rush yards, QB pass yards x top receiver yards) the simulator's own joint. Additional same-player mechanical pairs (targets x receptions, QB attempts x pass yards) and cross-player pairs
(QB attempts x RB1 carries, WR1 x WR2 receiving yards) only for independence/copulas.
Metrics: (i) 4-cell categorical log score of (X above own median, Y above own median); (ii) energy score of the standardised bivariate outcome with samples from copula + marginal quantile function (copulas only).
Primary (one per pair-type family, Holm over the pair types): best copula (Gaussian) minus independence, log score, test 2022-2026 (L0). The simulator joint is compared with the Gaussian copula, not with independence.
Out-of-era L1: 2006-2011 box-score pairs (player weekly stats were never used as player-forecast targets before 2013), simple EW-state marginal model fitted 2012-2017 and frozen, copula parameters fitted on
2012-2017 and frozen, evaluated once on 2008-2011 (2006-2007 warm-up). Candidates: independence, Gaussian copula, mixture. Minimum effect 0.005 per pair in 4-cell log score.

## Workstream 4: key-number margin replication (NFL-E53, E54)
Seasons that exist in `data/raw/nfl/games.csv` before 2008: 1999-2005 (scores of 1,845 games incl. playoffs). 1999 is used only as filter warm-up (cold start). 2003-2005 were looked at once in
Phase III (win log loss, margin CRPS vs a constant; no pmf evaluation) and are EXCLUDED here and left untouched. 2006-2007 were Phase I/II training seasons. Untouched evaluation seasons: **2000, 2001, 2002**.
Base distribution: Phase III QB-less state-space filter (`run_noqb_2017_oracle.pkl`, parameters frozen at 2006-2017; the filter predicts each game before updating, 1999 cold start excluded from scoring).
Key-number reweight: ratio of empirical to model-expected pmf per integer margin with the NFL-E36 recipe (`evalcore.keynumber_reweight`, +0.5 smoothing, |m|>28 set to 1), fitted ONLY on 2008-2017 predictions of that same filter and frozen to `data/processed/football_p4/keynum_ratio.json` (hash in `FROZEN_keynum.md`).
Primary (P1): reweight minus discretised Gaussian, margin log score, 2000-2002. Minimum -0.02; prior effect -0.127 (E36, 2022-26), sd of per-game difference 0.544, n about 780, so MDE (80%) about 0.055.
Secondary, Holm family of 3 with the primary: (P2) reweight minus moment-matched Skellam (mu1-mu2 = model mean, mu1+mu2 = model variance), (P3) reweight minus five-parameter key-number model (multipliers on |m| in {3,6,7,10,14} fitted on the same 2008-2017
data, all other margins 1). Also reported: CRPS, win probability change, key-number frequency by era (2000-02 vs 2008-17 vs 2022-26). Replication criterion: CI upper bound below 0 and point effect <= -0.02. One look; no refit after the look.
Intervals: season-week cluster bootstrap and per-game bootstrap, wider kept.

## Freeze
`labs/football/phase4/player/FROZEN_info.md` (ctx + opponent specs, hash of code and config), `FROZEN_keynum.md`, and `FROZEN_nfl_v2.0.md` (production spec, hash only, nothing changed).

## Multiplicity and bookkeeping
`n_variants_tried` = every configuration whose validation or test score was computed, reported in each experiment record; ablations and oracle variants count. Phase IV proposes nothing for `prospective.py` or the ledger.
