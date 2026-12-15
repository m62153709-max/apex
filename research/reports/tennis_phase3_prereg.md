# Tennis Phase III pre-registration (written after validation, before any Phase III test metric)

Data cutoff 2026-12-15. Same TennisMyLife files as Phases I-II (non-commercial research use); older holdout from the Sackmann archive mirror
(CC BY-NC-SA 4.0), 1991-1999, never modelled before Phase III.
**Seen data:** 2024 to 2026-11 test seasons were examined in Phase I, Phase II and the audit. Everything reported on them is "previously examined
seasons", not a clean holdout. Only the 1996-1999 look (one, frozen) and later prospective results are unseen.

## Splits and selection
- Warm-up 2000-2004; stack fits for validation use 2005-2020, for test 2005-2023. Validation 2021-2023. Test 2024-2026-11.
- Rating hyper-parameters (dynamic filter: 16; tuned Elo: 9) chosen by identical adaptive coordinate search, 220 evaluations each, on
  calibrated log loss over seasons 2014-2023 (all strictly before test). Scale `tau` fitted in the same window.
- Logistic C (grid 0.003..3, 7 values, each feature set), totals/sets baseline settings and challenger temperature/scales: validation 2021-2023 only.
- Frozen values: `data/processed/tennis_p3/ratings_{atp,wta}.json`, `phase3_config.json`.

## Models
- Challenger rating: Bayesian dynamic-ability filter (`labs/tennis/phase3/dyn.py`). Baselines: (a) tuned margin Elo with the same information
  (rank entry prior, best-of-5 scale, idle regression, margin of victory) and the same tuning effort (`elo3.py`); (b) Phase II strong logistic
  (`logit_p2`); (c) Phase I features + retuned Elo (`logit_e3`, the same-information logistic). The primary baseline for the stacked winner
  comparison is whichever of (b),(c) has the lower validation log loss: **logit_e3 on both tours**.
- Totals / set scores: baselines = Elo-closeness lookup (`cond_b`), closeness x serve-level lookup (`cond2`) and the Phase II chain anchored to the
  Phase II logistic (`ss_p2`). The primary baseline is the lowest on validation: **ss_p2 on both tours (games and sets)**.
  Challenger: same chain anchored to the dynamic-stack win probability (`dyn_T`: temperature-tempered pmf for games; `dyn_s` for set scores).

## Primary comparisons (delta = primary minus baseline, negative is better; tournament-start-date cluster bootstrap)
| ID (ATP / WTA) | Question | Baseline | Primary | Metric | Min effect |
|---|---|---|---|---|--:|
| TEN-E17 / E18 | winner, features added to tuned logistic | logit_e3 | logit_dyn | log loss | 0.002 |
| TEN-E19 / E20 | winner, stand-alone rating | e3_cal | dyn_cal | log loss | 0.002 |
| TEN-E21 / E22 | total games | ss_p2 | dyn_T | CRPS | 0.03 |
| TEN-E23 / E24 | set-score distribution (6 categories) | ss_p2_s | dyn_s | log score | 0.005 |
| TEN-E25 / E26 | older holdout 1996-99, stand-alone (frozen, one look) | e3_cal | dyn_cal | log loss | 0.002 |
Min-effect justification: 0.002 log loss (Phase II value; about 0.3 percent of 0.60 and the size the audit judged meaningful); 0.03 games CRPS (about
1 percent of 3.2-3.7); 0.005 nats for a six-category score (larger because categories are noisier). Holm over the 10 primaries; family m = 10.
Status rule (as Phase II): Preliminary only if the CI is below zero and the gain reaches the minimum; Rejected if the CI excludes a gain of that size;
else Inconclusive. Nothing is called Validated (auditor only).

## Validation results that shaped the plan (2021-2023, log loss / CRPS / log score)
ATP: logit_p2 0.5990, logit_e3 0.5981, logit_dyn 0.5978, e3_cal 0.6125, dyn_cal 0.6068; games CRPS ss_p2 3.5965, dyn_T 3.5929; sets ss_p2_s 1.3039, dyn_s 1.3027.
WTA: logit_p2 0.5987, logit_e3 0.5983, logit_dyn 0.5971, e3_cal 0.6083, dyn_cal 0.6027; games ss_p2 3.1969, dyn_T 3.1960; sets 1.2134 vs 1.2120.
**Expectation:** stand-alone gain over tuned Elo (about 0.003-0.006) but stacked gain below 0.002 on ATP and about 0.001 on WTA; totals and set-score
gains far below 0.03 and 0.005. Primary verdicts are expected Rejected/Inconclusive except the stand-alone ones.

## Known defects, stated in advance
- Dynamic-filter ATP `eta` (volatility) hit its search bound (-1.5); ATP `ret_var`, `rust_var`, `qs=0`; WTA `kappa5` at bound 0.5 is irrelevant (no best-of-5).
  Negative `eta` means volatile players get less drift, which contradicts the intended mechanism; the ablation will show whether it matters.
- Totals/sets baseline settings at grid edge after widening: ATP cond_b shrink 1500, sets scale `sl`=9 (challenger); these affect secondary baselines and the challenger's scale.
- `n_variants_tried` (configurations whose validation score was seen, per tour): 440 rating evaluations (220 + 220) + 28 logistic C fits + about 250 totals/sets
  settings scored + 2 validation-stage reruns of the totals grid = about 720. Ablations (9 per tour x 50 evaluations) are run after the test and counted separately.
- Old-era look: transfer test; coefficients fitted 2005-2023 (backward in time), WTA stack drops serve features, rating filters warm up on 1991-1995.

## After the test run
Any change after seeing results will be recorded here and in each experiment's `weaknesses`.
