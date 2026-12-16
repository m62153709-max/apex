# Independent audit, Phase IV: NBA player workstream (BB-E59 .. BB-E65) (2026-12-16)

Scope: `research/reports/bb_player_phase4.md` (incl. UPDATE), `bb_player_phase4_prereg.md`, `labs/basketball/phase4/player/` (code, STATE.md, FROZEN_HASHES*.json), saved predictions
`artifacts/predictions/BB-E59..E65.parquet`, intermediates `data/processed/basketball_p4/player/`, `docs/NBA_ARCHITECTURE.md`, `research/hypotheses/phase4_bb_player.json`.
Per-experiment records `research/audits/BB-E59.json` .. `BB-E65.json`. Audit code and result json in `labs/audit/phase4_nba_player/`
(e59_rescore, e59_shuffle, e60_rescore, e61_62_rescore, e63_rescore, e64_rescore, e64_es_indep, e65_pop, leak_pipeline, leak_perf, gamqr_rerun, write_records).
No ledger writes, no `apex.daily`, no git, no deletions, no paid or ESPN calls, no lab code edited. Heavy parts ran through `apex.resources run --name audit-nba4` (n_jobs=1).

**Verdicts: 0 Validated; 3 Replicated (E59, E60, E65, all scoped); 3 Inconclusive (E61, E63, E64); 1 Rejected (E62).** Test seasons 2025-27 are seen (Phases II-III) and no untouched player-level seasons exist, so Replicated is the ceiling.

| ID | Claim | Author | Audit | Own result |
|---|---|---|---|---|
| BB-E59 | participation ablation | Preliminary | **Replicated** | drop own status +0.1434 [0.135,0.151] (player cluster); role +0.0049; vacated +0.0028; EB +0.0018; rest +0.0016; all reproduced; shuffle ROLE +0.042, VAC +0.0084, REST +0.0067, EB +0.0023 |
| BB-E60 | minutes ablation | Preliminary | **Replicated** | cond. CRPS 3.098; ridge +0.114; role +0.125; vacated +0.100; status +0.001 (includes 0) |
| BB-E61 | 3PA grid repair | Inconclusive | Inconclusive | identical pmfs (selected decay/k equal in every fold); exact tie |
| BB-E62 | opponent adjustment | Inconclusive | **Rejected** | best -0.061% (3PA adjT1), minimum 0.5%; position x role worse on all stats |
| BB-E63 | additive QR / GAM | Preliminary | **Inconclusive** | pts -1.36% reproduced and survives a fair baseline (-1.37%); **3PM -1.11% is an artifact of a handicapped baseline (AQR is 1.5% worse than a pinball-optimal NB baseline)** |
| BB-E64 | copula / energy score | Inconclusive | Inconclusive | pooled ES -0.69% (report -0.71%); gain is the pts=pts3+3x3PM structure, not a copula; PRA CRPS -0.012 < 0.03 |
| BB-E65 | horizon curve | Preliminary | **Replicated** (retrospective) | 0.2035 / +0.021 / +0.043 / +0.078 / +0.087 / +0.151; no prospective evidence (n = 0) |

## (a) BB-E59 participation ablation
- **Recompute.** From the saved parquet (n=104,086): all drop-group differences reproduce to four decimals with date, game and player clusters (player widest: STATUS [0.135,0.151], ROLE [0.0041,0.0057], VAC [0.0022,0.0034], EB [0.0013,0.0023], REST [0.0012,0.0020]; WORK, START, SCRIPT, OPP include zero or are negative). I refit the full boosted learner (config C, n_jobs=1) for 2025-27: it reproduces the saved `p__full` to 1e-10.
- **Own-status leakage.** I rebuilt the whole feature pipeline (Phase II build + prepare, Kalman, workload, EB) and it equals the cached features exactly. Flipping only one player's own report status changes (for that player's row) only STATUS (st1-5, rank), EBC (eb_c), and the opponent's vacancy features (legitimate), plus eb_list and prev_listed in about 1% of rows (same player flipped earlier: a legitimate past status). VAC, REST, WORK, ROLE, START, OPP, SCRIPT and CTX do not move. The author's regrouping closed the rank / team_qmin / eb_c leaks; no residual own-status leakage remains in the non-status groups. Own-status removal in `teammate vacated minutes` is exact (team sum minus own term, float noise only).
- **Future perturbation.** Scrambling minutes, stats and scores of every game after 2025-01-01 changes none of the 60 feature columns of the 412,220 earlier rows (max abs diff 0.0), while later rows change (power). The Phase IV rate-engine features (position / position x role allowance, EW sums) pass the same test (max diff 0.0).
- **'No report' model is clean of status, but not of listing.** The candidate set includes anyone on the 1h report even without a recent appearance (9.6% of test rows; 94% of them Out, play rate 3.0%). Absence of appearances in the last 10 games thus reveals "is on the report" to `noreport` and `base`. Direction is conservative: on rows that exist independently of the report (90.4%), the STATUS drop is +0.149 and noreport +0.159 (pooled 0.143 / 0.153).
- **Removal vs shuffle** (model fitted on real data, test rows permuted within date, groups jointly): STATUS+EBC +0.971, ROLE +0.042 [0.040,0.044] (removal +0.0049), VAC +0.0084 (+0.0028), REST +0.0067 (+0.0016), EB +0.0023 (+0.0018). Removal understates reliance by 1.3x to 8.5x; ranking by reliance is STATUS >> ROLE > VAC > REST > EB (the removal order puts EB above REST). The report's "every other source is worth a few thousandths" is true of unique incremental value only. Own status is 94-95% of recoverable information, not "~97%".
- **Equal tuning.** All sets chose between the same two configs (C, D) on validation; `full` picked C, every other set D; validation gaps between C and D are about 1e-4, far below the 0.0016-0.0049 effects.
- Calibration of `full`: decile reliability within 0.01 (0.30-0.54 bin 0.419 vs 0.420).

## (b) BB-E60 minutes
Own conditional CRPS from the saved quantile arrays equals the lab to 1e-8 (full 3.0980, ridge 3.2118, drop VAC 3.1979, drop ROLE 3.2234, drop STATUS 3.0992, noreport 3.2650). Differences (widest cluster): ridge +0.114 [0.103,0.128], role +0.125 [0.115,0.135], vacated +0.100 [0.089,0.111], starter +0.014, rest +0.006, status +0.001 [-0.001,0.003], opponent -0.002 (dropping helps). Coverage by quantile level is calibrated (0.0247, 0.0484, 0.0968, 0.248, 0.502, 0.759, 0.907, 0.954, 0.977). Ridge vs boosted: two ridge penalties vs two near-identical boosted configs, ridge has no interactions, so "model class is worth 3%" is a statement about this ridge. Own status is conditional on playing; the unconditional score uses the BB-E19 participation OOF. Not rerun: minutes refits and any minutes shuffle ablation.

## (c) BB-E65 horizon
Own log losses: h1 0.2035, h3 0.2244, h6 0.2463, h12 0.2812, h24 0.2907, h36 0.3546 (noreport 0.3560). Differences vs h1: +0.021, +0.043, +0.078, +0.087 [0.082,0.092], +0.151 [0.143,0.159]. Reports are point-in-time: `status_at` takes the latest report with report_utc at or before tip minus H hours from an archive that keeps every hourly snapshot (about 20 per team-game; 30% of player-game keys change status across snapshots), so no later-revised status is used. Team-game coverage: 98% (1h), 91% (6h), 83% (12h), 75% (24h). Defects: (i) the row population is fixed to the 1h report (2.6% of rows have no 24h counterpart, appear with status 0, play rate 2.8%), flattering long horizons; on the clean subset the 24h-1h gap is larger (+0.092), so the conclusion is conservative; (ii) in 2019-21 early reports were much rarer (24h 0.47-0.67) than in test (0.75), so the 24h model is partly trained on a different regime; (iii) 36h is the no-report model by construction; (iv) the Out clamp p<=0.01 costs almost nothing (Out play rate 0.0004 at 1h, 0.0075 at 24h); (v) prospective n = 0 games.

## (d) BB-E61 / BB-E62
Test pmfs for 3PA are identical under both grids (selected decay/k identical in every stat and season, and interior to the grid). Own CRPS, relative to `base_new`: adjT1 pts -0.015%, reb +0.004, ast -0.008, 3PA -0.061, 3PM -0.012; adjPR1500 +0.03 to +0.13; ctxPR1500 +0.02 to +0.11. The 0.5% minimum is missed by every one of 15 tests (by a factor of 8 at best); I record E62 as Rejected (the author wrote Inconclusive). Baselines already carry teammate absence (usage_r). Only 3PA (E61) and pts (E62) are in the saved records.

## (e) BB-E63 additive QR / GAM
- Reproduced: AQR minus NB baseline pts -1.36% (game [-1.48,-1.24], date [-1.48,-1.25], player [-1.51,-1.22], 40-row blocks [-1.48,-1.24]); 3PM -1.11% (player [-1.43,-0.84]); reb +0.07%; ast -0.15%. CI width does not depend on the cluster.
- **Baseline defect.** The NB baseline's quantiles are continuity-corrected (k-0.5+w), which is not pinball-optimal for integer outcomes. With the pinball-optimal integer NB quantile the baseline improves by 0.22% (pts), 1.23% (reb), 2.09% (ast), 3.98% (3PM). AQR minus that baseline: pts -1.14% [-1.27,-1.02]; reb +1.31%, ast +1.98%, 3PM **+2.99%** (worse). With both rounded to integers: AQR pts -1.37% [-1.49,-1.24] (all three seasons negative), 3PM +1.50% worse, reb +0.22%, ast +0.70%; NB-GAM pts -0.64%. Points survives the 1% minimum; the 3PM "meets the minimum" claim is wrong. The continuity-corrected comparator was not pre-specified.
- Parity: baseline already has rest, pace, expected points and margin, usage_r (teammate-absence factor) and allowance; AQR features are sqrt(baseline mean), minutes, rest, career appearances, allowance, pace, home, usage_r: matched information, and AQR is a recalibration of the baseline mean. Baseline tuning 54 cells, AQR lambda 2 values.
- Calibration: upper levels are calibrated (0.75/0.90/0.95/0.975 hit 0.754/0.901/0.950/0.974 for pts); low levels are above nominal for both because of the atom at zero.
- **Post-freeze bugfix.** gamqr.py hashes 6024..43bb vs frozen cb1cb6..e4; mtime 11:46:19 is after the first gamqr test output (11:45:35). I reran the current gamqr.py for pts 2025 into a scratch dir: q_base, q_aqr, q_gam, q_xgbq, base_crps equal the saved arrays exactly (diff 0.0) and the NaN pattern of q_p2 is identical. The edit does not change challenger or baseline numbers.

## (f) BB-E64 copula / energy score
Saved per-row energy scores pooled (n=63,641): indep 0.8149, Gaussian 0.8106, t8 0.8108, empirical 0.8104, structural indep 0.8090, structural Gaussian 0.8092. The report's 0.8135/0.8093/0.8077 are unweighted means of three season means (2027 is partial, 7,909 rows); relative gains are -0.52% (Gaussian) and -0.69% (structural Gaussian) pooled vs -0.71% quoted; game [-0.76,-0.63]; date and player CIs identical. My independent all-pairs energy-score implementation (new seed, 1-in-4 of 2025): Gaussian -0.55%, structural independent -0.84%, structural Gaussian -0.80% vs independence, so the scoring is correct and scaled (fixed training SD; the estimator uses independent draws; no antithetic pairing in the final code). The structural form recovers the pts-3PM correlation by construction (observed 0.673/0.649/0.667; structural independent 0.674/0.668/0.658; independence about 0.37); a copula adds nothing on top of the structure (structural independent is as good as structural Gaussian: -0.0003 ES). PRA CRPS: structural minus independence -0.0095 [-0.0133,-0.0059] (own quantile CRPS -0.0123), far below the 0.03 minimum; PRA log score unchanged. Inconclusive confirmed.

## (g) Preregistration and freeze order
First freeze (07:01Z) re-hashed: common.py, part_ablate, min_ablate, part_horizon, perf_run, perf_engine, rates_base, build_horizons and the three frozen jsons match; first test outputs follow (02:01:37 participation, 08:05 minutes, 10:11 horizon, 10:53 perf). Second freeze 11:44:11 precedes the first gamqr (11:45:35) and copula (11:46:35) test outputs; the frozen jsons are written at the freeze minute. The prereg itself is not hashed and its mtime (11:46:19) is after all test runs, so the original table cannot be proved earlier than the tests (validation results written before, as the text says, cannot be verified). Inconsistencies: prereg table "4 configs" vs 2 in the final run; "0.123" vs report "0.003" for first-pass drop_STATUS; record n_variants_tried 352 (E59) and 140 (E60-E65) vs report ~620/88, ~550/144, 140; E59 record baseline field drop_EB. Holm families: E59 m=10 (reproduced; min p 0.0005), E60 m=9; E63 m=8 and E64 m=3 are not reported as Holm p-values. Minimum effects were applied as written except E62 status and E63's 3PM claim above.

## (h) Seen seasons
All test seasons 2025-27 were scored in Phases II-III; no player-level holdout exists. Nothing is Validated.

## (i) Leakage by perturbation
Participation pipeline: pass (section a). Rate engine (allowance ratios, EW histories): pass. Not tested: Phase III perf `usage_r` and `grp` (audited in Phase III), the minutes distribution layer beyond code review.

## Defects to fix
1. E63: the 3PM result (and report/record/hypothesis BB-P4-H3 wording) is refuted by a pinball-optimal baseline; use integer quantiles for the NB baseline.
2. E59: report "~97%" should read 94-95%; state that removal numbers are unique value and shuffle numbers reliance (ROLE 0.042); disclose that row membership leaks listing into noreport/base.
3. E65: population fixed to the 1h report; document and, for prospective scoring, define the population from the roster at each offset.
4. E64: report pooled, not season-averaged, scores; state that the gain is the structure (s_indep == s_gauss).
5. Bookkeeping: n_variants_tried in records, prereg "4 configs", "0.123" vs "0.003", unhashed prereg, gamqr.py post-freeze hash.
6. E62: status should be Rejected, not Inconclusive.

## Not rerun
Validation selection passes (88 + 144 + 140 fits), minutes refits and shuffles, boosted QR / GAM refits other than pts 2025, copula refits other than the 2025 energy-score subsample, rate-engine refits, prospective snapshots (no resolved games).
