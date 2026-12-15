# Tennis Phase III: dynamic ability models (2026-12-15)

Author statuses only (not audited). Non-commercial research data; no betting advice. Pre-registration `tennis_phase3_prereg.md`; frozen spec
`labs/tennis/phase3/FROZEN.md` (hash 91c57b62def2b9f4a3d2e517a457474763787a2a22dac40f2a77df8cac346e82). Hypotheses `research/hypotheses/phase3_tennis.json`.
**The 2024-2026 test block is "previously examined seasons".** The only unseen look is the 1996-1999 holdout. Nothing here is Validated.

## Ordering check
Pre-registration file mtime 13:50:04 local, FROZEN.md 13:50:10, first test experiment saved 13:50:16 local (18:50:16 UTC in the JSON). No test metric of Phase III was
computed before the prereg; there is no version control, so this rests on file times. The totals/sets validation grids were widened once after a first
validation run (grid-edge fix) and re-run; this is counted in n_variants_tried (about 720 per tour). The prereg's "expectation" paragraph was written after validation.

## Models and mathematics
**Dynamic filter** (`dyn.py`). Latent per player p: overall ability theta_p and surface offsets phi_{p,s}. Match observation (winner w, loser l, surface s):
P(w wins) = sigmoid(kappa * g * D), D = (theta_w + phi_{w,s}) - (theta_l + phi_{l,s}), kappa = kappa5 for best-of-5 else 1, g = 1/sqrt(1 + pi kappa^2 V/8) with
V the posterior variance of D (probit approximation of E[sigmoid(kappa D)], so the predictive probability integrates rating uncertainty).
Quasi-likelihood target y* = 1 - lam (1 - min(1, 0.5 + 3 (share_w - 0.5))), share = winner's game share.
Prior and dynamics: theta_new ~ N(e0 + beta_r (4.5 - log rank), v_entry); phi ~ N(0, vs_s) (partial pooling toward the overall ability; surface-specific variance);
between matches v += q exp(eta (sigma_p - 1)) dt (random walk; sigma_p an EWMA of the player's surprise = player-specific volatility), mean += age drift
(a_young * clip((25-age)/5,0,1.5) - a_old * clip((age-29)/5,0,2)) dt/365, layoff > 90 days adds rust_var and rust_mean, a retirement adds ret_var next match.
Update (diagonal assumed-density / extended Kalman, as in Glicko and Weng-Lin): m_c += sign v_c kappa g (y* - p); v_c *= 1 - v_c kappa^2 g^2 p(1-p).
Estimation: empirical-Bayes hyper-parameters (16) by adaptive coordinate search on calibrated log loss 2014-2023; no latent-state MCMC. Cost: 1 s per full pass of 80k matches, state O(players).
Identifiability: only differences matter; the level is fixed by the priors; phi vs theta by the prior variances. Failure modes: diagonal approximation ignores covariances; negative eta (below) shows
the volatility term does not behave as designed; uncertainty only widens via time and layoff; no injury data.
**Baseline Elo** (`elo3.py`): margin-of-victory Elo with overall + surface ratings, idle regression, best-of-5 scale and rank entry prior, 9 hyper-parameters, same search/window/budget (220 evaluations).
**Stacks**: logistic on Phase I features + Elo (`logit_e3`) vs + dynamic features (`logit_dyn`); `logit_p2` is the Phase II strong logistic.
**Totals / sets**: analytic point-to-match Markov chain integrated over serve-state uncertainty (Phase II), anchored to the dynamic-stack win probability; games pmf tempered by T (validation 1.066 ATP, 1.009 WTA);
set-score table from the same chain (`sets.py`, checked against `match_dist`). Distributions are for completed standard-format matches (conditional on completion).

## Results (test, previously examined seasons; delta = primary minus baseline, negative better; 95% CI clustered by tournament week)
| ID | Question | n | Baseline | Primary | Delta [CI] | p | Min | Status |
|---|---|--:|--:|--:|---|--:|--:|---|
| TEN-E17 | ATP winner, dynamic features added to tuned logistic | 8,786 | 0.6076 | 0.6069 | -0.0007 [-0.0019, +0.0005] | 0.251 | 0.002 | Rejected |
| TEN-E18 | WTA, same | 7,814 | 0.6047 | 0.6040 | -0.0007 [-0.0015, +0.0001] | 0.070 | 0.002 | Rejected |
| TEN-E19 | ATP stand-alone rating vs tuned Elo | 8,786 | 0.6213 | 0.6175 | -0.0038 [-0.0071, -0.0006] | 0.021 | 0.002 | Preliminary |
| TEN-E20 | WTA stand-alone | 7,814 | 0.6130 | 0.6095 | -0.0035 [-0.0062, -0.0008] | 0.009 | 0.002 | Preliminary |
| TEN-E21 | ATP total games CRPS vs Phase II chain | 8,472 | 3.6120 | 3.6087 | -0.0034 [-0.0090, +0.0023] | 0.229 | 0.03 | Rejected |
| TEN-E22 | WTA total games | 7,580 | 3.2148 | 3.2108 | -0.0040 [-0.0063, -0.0018] | <0.001 | 0.03 | Rejected |
| TEN-E23 | ATP set-score log score | 8,472 | 1.3065 | 1.3072 | +0.0007 [-0.0009, +0.0023] | 0.392 | 0.005 | Rejected |
| TEN-E24 | WTA set-score | 7,580 | 1.2319 | 1.2302 | -0.0017 [-0.0030, -0.0005] | 0.006 | 0.005 | Rejected |
| TEN-E25 | ATP 1996-99 holdout, stand-alone (frozen, one look) | 14,257 | 0.6176 | 0.6130 | -0.0046 [-0.0070, -0.0022] | 0.0003 | 0.002 | Preliminary |
| TEN-E26 | WTA 1996-99 holdout | 11,431 | 0.5709 | 0.5709 | -0.0001 [-0.0024, +0.0022] | 0.97 | 0.002 | Inconclusive |
Holm over the 10 primaries (m=10): E22, E25 and E24 pass, E20 (adjusted 0.063) and E19 (0.13) do not. E22 and E24 pass Holm but their gains are below the minimum effects, so they stay Rejected.
Sets log score is categorical (the saved record uses "count" with category index 0..5; only the log score is meaningful there).

### Test log loss, all models (ATP / WTA)
logit_p2 0.6071 / 0.6055; logit_e3 0.6076 / 0.6047; logit_dyn 0.6069 / 0.6040; logit_ss (Phase II state-space) 0.6062 / 0.6049; Elo stand-alone 0.6213 / 0.6130; dynamic stand-alone 0.6175 / 0.6095.
logit_dyn vs logit_p2 (best Phase II winner model): ATP -0.0003 [-0.0018, +0.0012]; WTA -0.0015 [-0.0026, -0.0005] (both below 0.002). logit_dyn vs logit_ss: ATP +0.0007, WTA -0.0010 [-0.0020, +0.0001].
Retuning Elo did not help the stack on ATP (logit_e3 - logit_p2 +0.0004) and helped slightly on WTA (-0.0008 [-0.0016, -0.0000]).
Games CRPS (ATP / WTA): cond_b 3.6563 / 3.2334; cond2 3.6382 / 3.2299; Phase II chain 3.6120 / 3.2148; dynamic anchored 3.6107 / 3.2112; tempered 3.6087 / 3.2108.
Tempered dynamic chain vs the strongest simple lookup (cond2): ATP -0.0295 [-0.0433, -0.0159], WTA -0.0192 [-0.0268, -0.0109], the chain's own advantage (Phase II finding), not the new structure.
Older-era log loss (ATP / WTA): Elo 0.6176 / 0.5709, dynamic 0.6130 / 0.5709; no-serve stack Elo 0.6170 / 0.5631, dynamic 0.6138 / 0.5612 (secondary stack deltas -0.0032 [-0.0046,-0.0020], -0.0019 [-0.0030,-0.0008]).

### Calibration by history length (test; matches in the record of the less experienced player)
| min matches | ATP logit_e3 | ATP logit_dyn | WTA logit_e3 | WTA logit_dyn |
|---|--:|--:|--:|--:|
| 0-10 (n 1,228 / 932) | 0.5653 | 0.5683 | 0.5561 | 0.5571 |
| 10-30 (1,328 / 1,116) | 0.6296 | 0.6296 | 0.6384 | 0.6354 |
| 30-100 (2,642 / 2,496) | 0.6307 | 0.6289 | 0.6121 | 0.6113 |
| 100+ (3,588 / 3,270) | 0.5968 | 0.5954 | 0.6015 | 0.6010 |
Calibration slopes sit at 0.75-0.98 (over-confidence) for 10-100 matches for every model. Pooling (rank prior, surface pooling) does not clearly help sparse histories; stand-alone dynamic at <10 matches on ATP is worse and over-confident (0.6188 vs 0.6167, slope 0.77).
Temperature and beta recalibration (fitted on validation) change log loss by under 0.0005 in every bucket. TEN-H23 Inconclusive.

## Interpretation
- A tuned Bayesian state-space rating with uncertainty-aware prediction, rank prior, age drift and margin target is a better stand-alone rating than an equally tuned Elo by 0.0035-0.0046 log loss on both tours (and on ATP 1996-99), consistent with the REP-E24 caution that part of earlier Elo "gains" came from poor tuning; here the baseline was tuned with the same search.
- That gain mostly disappears once the strong logistic has the Phase I rank, points, age, form and surface features (-0.0007 on both tours, below 0.002). Phase II's conclusion stands: added structure gives no practical gain over a strong logistic.
- Totals and set scores: no practical gain over the Phase II chain (0.003-0.004 CRPS, minimum 0.03). Integrating uncertainty in the chain (Phase II) is the useful ingredient, not the new rating.
- The WTA older-era result is null (stand-alone equal), so the stand-alone advantage is not uniform across eras.

## Limitations
Seen test seasons; hyper-parameters tuned on 2014-2023; diagonal filter; ATP volatility `eta` hit its bound (-1.5, wrong sign) and surface drift `qs`=0, so volatility and surface-drift structure may be inactive; some secondary baseline settings sit at the edge of a widened grid
(ATP cond_b shrink 1500; ATP set-score challenger scale 9). **Ablations (TEN-H24) were not run**; component attribution is untested. No injuries or withdrawals, tournament-start dates, no qualifying/Challenger history.
Older-era look: coefficients fitted 2005-2023, WTA has no serve statistics, mirror data unofficial. Non-commercial licences (TML; CC BY-NC-SA).

## Prospective proposal (not implemented, needs audit and director approval)
Nothing is proposed for `prospective.py`. If the director wants the stand-alone rating as an extra record field, spec tennis-p3-v1 would become model_version `tennis-v3.0-dyn` with the same frozen files; given the stacked result (-0.0007) there is no case for replacing tennis-v2.0.

## Reproduce
```
uv run python -m labs.tennis.phase3.tune_ratings --tour atp --budget 220   # then wta
uv run python -m labs.tennis.phase3.experiments --stage val
uv run python -m labs.tennis.phase3.experiments --stage test
uv run python -m labs.tennis.phase3.old
```
