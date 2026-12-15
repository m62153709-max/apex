# Independent audit, Phase III: NFL (E22..E31, E32..E39), MLB (E20..E25), tennis (E17..E26) (2026-12-15)

Scope: `research/reports/{nfl_workload,nfl_team,baseball,tennis}_phase3.md`, their pre-registrations, `labs/football/phase3/`,
`labs/baseball/phase3/`, `labs/tennis/phase3/`, `tests/test_mlb_suspended.py`. Basketball is audited by someone else.
Per-experiment records: `research/audits/<ID>.json` (33 files). Code: `labs/audit/phase3/` (rescore, nfl_team_audit,
nfl_strong_baseline, mlb_dyn_leak, mlb_compare, mlb_baseline, ten_baseline, ten_leak, verdicts_p3; each with a `.json`).
Nothing was written to `artifacts/ledger/`; `apex.daily` was not run; no lab code was edited; n_jobs=1 throughout.

**Verdicts: 0 Validated, 4 Replicated, 14 Inconclusive, 15 Rejected.** Nothing can be Validated: all 2022-26 / 2024-26 test seasons
were seen in Phase I/II. Replicated = pre-registered comparison reproduced from saved predictions with own scoring, widest-cluster
CI below zero, point effect at or beyond the minimum, Holm satisfied in its family, no leakage, survives my stronger comparator.

| ID | Author | Audit | Reason (own rescoring, test, widest-cluster CI) |
|---|---|---|---|
| NFL-E22 | Inconclusive | Inconclusive | Retuned baseline beats Phase II baseline by -0.0026 [-0.0032,-0.0019] of 0.373 (0.7%); below 1% minimum |
| NFL-E23 | Inconclusive | Inconclusive | structural-tuned -0.0056 [-0.0205,+0.0113] |
| NFL-E24 | Rejected | Rejected | +0.0004 |
| NFL-E25 | Rejected | Rejected | +0.0167 |
| NFL-E26 | Rejected | Rejected | +0.0203 (worse) |
| NFL-E27 | Rejected | Rejected | +0.0821 (worse) |
| NFL-E28 | Preliminary | **Inconclusive** | -0.0654 [-0.1123,-0.0173], passes 1% minimum but Holm over the 7 primaries with widest (player) cluster = 0.07 (lab 0.028 uses date clusters); Phase II blend still better by 0.023 |
| NFL-E29 | Rejected | Rejected | +0.0058 |
| NFL-E30 | Inconclusive | Inconclusive | -0.0001 |
| NFL-E31 | Preliminary | **Inconclusive** | -0.0677 vs independence, a strawman (own-stat pairs mechanically dependent); no copula comparator |
| NFL-E32 | Inconclusive | Inconclusive | -0.0016 [-0.0089,+0.0053] |
| NFL-E33 | Rejected | Rejected | ssm worse than Elo +0.0059 |
| NFL-E34 | Rejected | Rejected | +0.0031 |
| NFL-E35 | Rejected | Rejected | ssm worse than ridge +0.078 [+0.020,+0.140] |
| NFL-E36 | Rejected | Rejected (primary); key-number reweight finding Replicated as exploratory | primary +0.0049; reweight -0.1266 [-0.155,-0.097] |
| NFL-E37 | Inconclusive | Inconclusive | -0.0499 vs -0.05 minimum, Holm 0.093, observed weather |
| NFL-E39 | Inconclusive | Inconclusive | -0.0016 |
| MLB-E20 | Preliminary | **Replicated** | -0.02499 [-0.0311,-0.0189]; Phase II -0.02456 |
| MLB-E21 | Preliminary | **Replicated** | -0.00225 [-0.00256,-0.00196] log score |
| MLB-E22 | Preliminary | Inconclusive | -0.00210 [-0.00353,-0.00078]; 2025 alone -0.00077 below minimum (as Phase II) |
| MLB-E23 | Preliminary | Inconclusive | -0.02909 vs weak baseline; -0.0070 vs fair shared-effect comparator (minimum -0.01) |
| MLB-E24 | Preliminary | **Replicated** | -0.00568 [-0.00796,-0.00338], all three seasons |
| MLB-E25 | Inconclusive | Inconclusive | vs log5 -0.00246 (minimum -0.005); vs multinom -0.00020 [-0.00045,+0.00002] |
| TEN-E17 / E18 | Rejected | Rejected | -0.0007 [-0.0020,+0.0006] / [-0.0016,+0.0001] |
| TEN-E19 | Preliminary | **Inconclusive** | -0.0039 [-0.0073,-0.0004]; Holm over 10 = 0.20 |
| TEN-E20 | Preliminary | **Inconclusive** | -0.0035 [-0.0062,-0.0005]; Holm 0.13 |
| TEN-E21..E24 | Rejected | Rejected | gains 0.003-0.004 CRPS (min 0.03), 0.0017 log score (min 0.005) |
| TEN-E25 | Preliminary | **Replicated** | ATP 1996-99 -0.0046 [-0.0071,-0.0022], Holm 0.01, all four seasons negative |
| TEN-E26 | Inconclusive | Inconclusive | WTA 1996-99 -0.0001 |

## 1 Leakage (all by perturbing the future and re-running the real code)
- **NFL player/state/share features**: the lab's `leak.py` permutes post-2023-10-01 outcomes; I read it and judge it adequate (state, team volume and row
  attachment are tested; `merge_asof` with `allow_exact_matches=False`). The structural simulator's team-volume regression uses pre-game Elo margin,
  pre-game points for/against, weather, QB change/out: all known before kickoff (traced to `phase2/table.py`: `margin=sign*x.elo`, `team_pts=home_pf`). Not rerun by me.
  The 2026 week-14 exclusion (402 mislabelled rows) is applied.
- **NFL team Kalman filter**: I re-ran `ssm.run` with scores of all 1,345 games from 2022 permuted and shifted; margin/total mean and variance of the 6,137
  earlier games changed by exactly 0.0 (power: later games moved by 18 points). Prediction is made before the update. The starting QB is the actual starter
  (oracle); the lab reports this flatters win log loss by 0.004-0.006 (E34) and applies it equally to both sides.
- **MLB corrected tables**: all 36 suspended gids are removed from `plate_appearances`, `batting`, `games` (monkey-patch applied before the Phase II modules call
  `D.*`; the Phase I feature table already excluded them). I checked every saved E20..E25 prediction file: 0 rows of a suspended gid. The 3 regression tests pass (12 s).
  The test does detect the leak: the uncorrected pipeline changes when later outcomes are scrambled; the corrected one does not. Its coverage is limited
  (one 2018 window; workload `starts_table` and participation `candidates` only, not the rate/PA tables), but the fix is an exclusion applied at source, so the
  limited coverage is not a hole. The corrected reruns refit the models (every probability differs by 1e-4..1e-3; simulation pmfs by Monte-Carlo noise),
  and primary-minus-baseline reproduces Phase II within 0.0004 and my rescoring equals the lab values to five decimals. Faithful.
- **MLB-E25 filter**: I scrambled 475k PA outcomes after day 3447 and re-ran `league_logit` and the day-batched filter with the frozen hp: earlier abilities,
  variances and league offsets change by 0.0 (power: 1.9 logits later).
- **Tennis filters**: flipping winners/losers, ranks, ages and scores of all 2024+ matches leaves every pre-cut Elo and dynamic-filter output unchanged on both
  tours (power: up to 8-9 logits). Orientation is alphabetical, not winner.

## 2 NFL-E36 "empirical key-number reweighting" (-0.127)
The gain is real and out of sample, and not a modelling advance. Code (`evalcore.keynumber_reweight`, `final.py`): one empirical/predicted ratio per integer
margin (57 free ratios within |m|<=28, 1 beyond), fitted on the filter's walk-forward Gaussian pmfs and outcomes of **2008-2017 only**, applied to 2022-26.
Test is not in the fit. My checks: (a) reproduced from the saved pmfs, test -0.1266 [-0.155,-0.097], validation -0.1066, every test season -0.09 to -0.15;
(b) own refit on validation 2018-21 only: -0.0989 [-0.126,-0.071]; symmetric (pooled +/-m) refit: -0.1254; (c) fitting on the test itself gives -0.177, so the
lab's number carries little in-sample inflation; (d) mechanism: observed P(|m|=3)=0.155, 2006-17 raw frequency 0.145, Gaussian 0.054; margins 3/6/7/10/14 are 39% of games and
gain 0.61 nats each while other margins lose 0.18; CRPS improves 0.020; win probabilities change by 0.005 on average. So the Gaussian comparator is simply blind to the
score lattice; the "result" is the known Phase I finding. It was not a pre-registered primary (primary P3 is compound vs Gaussian, rejected) and was viewed on
validation: exploratory. Fair use: a recalibration layer for exact-margin/spread-type pmfs, not an evidence of a better game model.

## 3 Baseline fairness (independent tuning)
- **NFL** (`nfl_strong_baseline`): I rebuilt the lab's tuned baseline from its frozen config (matches saved quantiles to 1e-10) and added a walk-forward Poisson
  context adjustment with the information the structural volume model uses (Elo margin, points, weather, home, QB out). It did not help any stat enough to matter
  (rec_yds -0.027, rush_yds -0.008 of ~12) and hurt pass attempts (4.976 vs 4.804), so the structural simulator still loses to or ties it on six of seven targets and
  wins on pass attempts (-0.237 against my worse comparator, -0.065 against the lab's). The structural model has context inputs the lab baseline lacks; this is moot where it
  loses and an unresolved confounder for E28. The E22 retune is genuine (421 validation evaluations counted: 43+53+73+53+73+53+73, plus 2+5 = 428, exact), and still leaves
  the Phase II qgb/mc primaries ahead (tuned minus p2prim +0.0032 standardised). Remaining edges (k, rate half-life) favour the baseline slightly and do not change any verdict.
- **Tennis** (`ten_baseline`): continued the lab's coordinate search for Elo (200 evaluations from its optimum, plus 200 from a perturbed start) on the same 2014-23 window:
  tuning loss 0.60051 -> 0.60048 (ATP), 0.61597 -> 0.61595 (WTA); test 0.6213 -> 0.6212 / 0.6213 and 0.6130 -> 0.6129 / 0.6131. The Elo baseline is converged; lab test numbers
  reproduce exactly. The challenger has 16 hyper-parameters vs 9 (same 220-evaluation budget), but the tuning-window gain (0.0046/0.0039) matches the test gain (0.0038/0.0035).
- **MLB** (`mlb_baseline`): recalibrating log5 on validation with 8 free parameters gains only 0.00009 on test; dyn_full is still -0.0024 better than it and indistinguishable
  from the Phase II multinomial (-0.0002). Drift adds nothing (static minus dyn -0.00002); log5/multinom are not under-tuned.

## 4 Pre-registration order and multiplicity (file times; no version control)
| workstream | prereg | frozen/ratings | first test artefact | verdict |
|---|---|---|---|---|
| NFL workload | 08:25:08 | baseline config 02:55 | final sims 08:40-08:46, saves 12:32 | consistent |
| NFL team | 17:54:43 | theta files 02:52-14:59, elo 17:54:51 | final.py run, saves 17:56:14 | consistent, but run pickles with test rows existed from 13:26 and the prereg was written 4 h later; no scoring is shown before 17:56 |
| MLB | 13:16 | hp.json 12:36 | P_*.npy 12:41-13:16 (test rows, unscored per code), results 13:16:55 | prereg is later than the primary prediction file; rests on the code scoring only validation in `fit` |
| Tennis | 13:50:04 | FROZEN 13:50:10, ratings 13:17/13:41, config 13:43 | E17 saved 13:50:16 | consistent; 14 of 15 FROZEN hashes recompute (hypotheses JSON edited after freezing) |
Single test evaluation: each experiment saved once; dry runs cannot be excluded. n_variants_tried: NFL workload 428 verified; NFL team 32 (omits the 654-evaluation Elo search, which was on 2008-2017
training data); MLB-E25 74 (64+10); tennis report says about 720 per tour but the experiment JSONs say 480/481 (defect: reconcile). No NFL/MLB spec has a FROZEN.md hash listing (PROTOCOL_HOLDOUT section 1); the
NFL 2003-05 look is described as "frozen spec" without one, and its comparator is a constant Gaussian (mean 2, sd 13.3), so that look is weak and was Inconclusive on win log loss anyway.

## 5 Metrics, clusters, multiplicity
Every primary delta was recomputed with my own scorer (corrected quantile-level weights = width of the tau interval per level; discrete CRPS; log score; day/ISO-week/game/player or tournament clusters, 2000 resamples; widest CI kept). All reproduce
the lab to the last printed digit except bootstrap noise (e.g. NFL-E28 -0.06542 vs -0.0654; MLB-E25 -0.00246; TEN-E25 -0.00460). Holm per sport family (`holm.json`, widest-cluster p): NFL workload E23-E29: only E28 is non-trivial (0.07 adjusted);
NFL team P1-P4: E35 0.044 (but it is a worse-than-baseline result), E37 0.093; MLB reruns all below 0.01; tennis E22 0.01, E25 0.01, E24 0.064, E20 0.13, E19 0.20.

## 6 Conclusions checked
- **NFL structural simulator**: beats tuned only on pass attempts and that does not survive the widest-cluster Holm and is 0.023 behind Phase II; it is worse than Phase II primaries on every target (+0.007 to +0.93). Confirmed. Ablations are lab descriptions, not re-derived.
- **NFL team**: state space is not better than QB-Elo (+0.0059), is worse than the Phase II ridge on margin CRPS, QB state helps in ablation (lab), key-number recalibration is the only robust positive.
- **MLB**: PA model -0.0025 vs log5, equal to Phase II; suspended-game fix changes results by under 0.0004. Confirmed.
- **Tennis**: stand-alone dynamic filter beats converged Elo by 0.0035-0.0046 (ATP twice, including an out-of-era single look; WTA out-of-era null); nothing in the stack (-0.0007), totals or sets. Stand-alone result is the only positive; E25 is Replicated, E19/E20 miss Holm.
- **Out-of-era looks**: tennis 1996-99 used hyper-parameters tuned 2014-23 and frozen before the look (hashes verified, ordering consistent); stack coefficients are backward-fitted (disclosed). NFL 2003-05 was a single look but unfrozen.

## 7 Power
Lab MDEs (NFL ~1,340 games: win log-loss MDE about 0.012, margin CRPS 0.085) are consistent with my intervals: NFL team primaries could not detect the pre-registered 0.004. A single NFL season detects only about 0.027. Tennis stand-alone gains of 0.0035-0.0046 are about 1.5-2 SE (ATP, one-tour p 0.02-0.03), which is why E19/E20 fail Holm but E25 (n=14,257) does not. MLB PA effects of 0.0002-0.0025 are precisely estimated (n=548k) but practically negligible. Prospective confirmation of any of these win-probability gains would take many seasons (PROTOCOL_HOLDOUT section 4).

## Defects to report
1. NFL-E28 headline Holm p=0.028 uses date clusters; widest cluster gives 0.07. 2. NFL structural volume model and tuned baseline use different information (no like-for-like baseline). 3. NFL-E31 comparator trivial. 4. No FROZEN.md hash listings for NFL/MLB (NFL 2003-05 "frozen" look and MLB-E25 unfrozen). 5. Tennis n_variants_tried 480/481 (JSON) vs about 720 (report); `research/hypotheses/phase3_tennis.json` edited after freezing; ablations never run. 6. MLB-E25 prereg file time later than the primary test-row prediction file. 7. NFL team n_variants_tried 32 omits the Elo search. 8. Key-number reweight not pre-registered. 9. MLB regression test covers one 2018 window and only the workload/participation features.
Not rerun: the NFL structural simulation (1.5 min/season x 5 + ablations), the 421-evaluation baseline tuning, the 220-evaluation tennis filter searches, the Phase II pipelines on corrected tables (E20-E24), the MLB-E25 fixed-effect fits, and the NFL type-II ML fits. Everything else above was recomputed.
