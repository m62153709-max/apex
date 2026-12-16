# Independent audit, Phase IV: NFL player workstream (NFL-E40, E42..E53) (2026-12-16)

Scope: `research/reports/nfl_player_phase4.md`, `nfl_player_phase4_prereg.md`, `labs/football/phase4/player/` (code, STATE.md, FROZEN_*.md), saved predictions
`artifacts/predictions/NFL-E40..E53.parquet`, intermediates `data/processed/football_p4/`. Per-experiment records `research/audits/NFL-E*.json` (13 files; E41 does not exist).
Audit code `labs/audit/phase4/` (rescore_nfl4, dep_rescore, keynum_light, keynum_audit, leak_opp, shuffle_abl, write_records; each with a `.json`).
Nothing written to `artifacts/ledger/`; `apex.daily`, git, deletions and paid/ESPN calls not used; no lab code edited. Heavy parts (filter rerun, opponent-state rebuild, shuffle refits) ran through
`apex.resources run --name audit-nfl4` (n_jobs=1); the saved-prediction rescoring ran unwrapped as the resources docs allow.

**Verdicts: 0 Validated, 2 Replicated (E52 scoped, E53), 5 Inconclusive (E40, E47, E49, E50, E51), 6 Rejected (E42-E46, E48).** Nothing can be Validated: test seasons 2022-26 are L0 (seen), the two
backward-in-time looks (2000-02 margins, 2008-11 box scores) are L1 and support Replicated at most.

| ID | Claim | Author | Audit | Own rescoring (widest-cluster CI) |
|---|---|---|---|---|
| NFL-E42 targets | structural vs ctx baseline | Rejected | Rejected | +0.0027 [-0.0111,+0.0192]; no-difference |
| NFL-E43 receptions | | Rejected | Rejected | +0.0080 [-0.0013,+0.0186] |
| NFL-E44 rec yds | | Rejected | Rejected | +0.1082 [+0.0158,+0.2142] structural worse |
| NFL-E45 carries | | Rejected | Rejected | +0.0288 [-0.0010,+0.0637] |
| NFL-E46 rush yds | | Rejected | Rejected | +0.1130 [+0.0075,+0.2296] structural worse |
| NFL-E47 pass att | structural beats ctx | Preliminary | **Inconclusive** | -0.0835 [-0.1438,-0.0279]; Holm 0.021 (player cluster), 0.054 over all 21 primaries; Phase II primary still better by 0.0228 |
| NFL-E48 pass yds | | Rejected | Rejected | +0.0981 [-0.3035,+0.5227]; Phase II primary better by 0.93 |
| NFL-E49 | ctx vs Phase III tuned (pooled) | Inconclusive | Inconclusive | -0.00218 [-0.0029,-0.0014] (-0.39%), minimum 1% |
| NFL-E50 | opponent adjustment (pooled) | Inconclusive | Inconclusive | -0.00026 [-0.00045,-0.00005] (-0.07%), minimum 0.5% |
| NFL-E51 | simulator joint vs copula | Inconclusive | Inconclusive | simulator - copula -0.0012 [-0.0019,-0.0005], minimum 0.003 |
| NFL-E52 | copula vs independence; L1 2008-11 | Preliminary | **Replicated** (4 of 5 L1 pairs) | L0 -0.306 [-0.312,-0.301] pooled; L1 -0.07..-0.38 nats; targets x receptions not replicated |
| NFL-E53 | key-number reweight, 2000-02 | Preliminary | **Replicated** | -0.1667 [-0.2044,-0.1286] vs Gaussian; 3/3 seasons negative |
| NFL-E40 | season win totals | Inconclusive | Inconclusive | log scores reproduced; target is not a pre-season forecast |

## (a) Information parity (E42-E49)
- **Own scoring reproduces the lab** to four decimals for every stat (means and differences; the corrected spacing-weighted quantile CRPS is already in `apex.metrics`).
  I recomputed the ctx test quantiles from the frozen config for targets, rec yds, pass att and carries: they equal the saved E42-E48 `q__ctx` columns (e.g. 1.226491 vs 1.226491).
- **Same information.** The ctx baseline takes the structural simulator's inputs (Elo margin, pre-game points, weather, QB change/out, status/practice, role/snap state, teammate absence, rest), through a context-Poisson team volume and a ridge-Poisson corrector. Tuning used 2018-2021 only (no test number before the prereg: all `val` caches precede
  23:58:22; first test cache 00:00:22). Selection among M0-M3 is by validation. The information sets match; the dispositive caveat is the **budget**: ctx had 696 + 486 (superseded run) validation evaluations; the simulator had 2. The verdict "structural is no better than ctx" is therefore a conservative test of the simulator and cannot say the simulator class is inferior at equal tuning. It does, however, say that a
  strong simple model absorbs the information advantage, which was the Phase III unresolved confound.
- **Verdict reproduces**: structural minus ctx is +0.003 to +0.113 (worse or equal) on six of seven stats; widest CIs exclude zero only for rec yds and rush yds (adverse); pooled +0.0023 [-0.0005,+0.0055]. ctx beats Phase III tuned by 0.39% pooled (-0.0022 [-0.0029,-0.0014]; per stat Holm significant for targets, receptions, rec yds), under the 1% minimum.
- **Pass attempts E47.** Reproduced: -0.0835 [-0.1438,-0.0279] (all five seasons negative, -0.03 to -0.15). Not Replicated: the lab's Holm 0.002 uses date and game clusters; with the player cluster the Holm over the seven P1 tests is 0.021 and over the 21 P1+P2+P3 primaries 0.054. ctx is **worse** than the Phase III tuned baseline on test (4.8223 vs 4.8042; ctx was chosen over M0 by 0.02% on validation); against tuned the structural gain is -0.0654 [-0.1123,-0.0173], the Phase III E28 number already audited as Inconclusive. The Phase II primary (4.7160) still beats the simulator (4.7388; +0.0228 [-0.011,+0.058]).
  Phase II remains the best pass-attempts model; the simulator's edge over simple baselines is a game-script/volume effect with no new data behind it.

## (b) Marginal value by information source
Lab numbers (removal and refit, test, % of ctx CRPS) are internally consistent with `info_results.json`: role +0.34 to +0.47 on targets, receptions, rec yds; all else within +-0.1 except script on pass att +0.42, ctx volume on pass att +0.84, QB on pass yds -0.26, status on pass att -0.15.
I added a **shuffle** ablation (model fitted on real features, test rows permuted within the same week, 4 stats, `shuffle_abl.json`):

| stat | script | weather | QB | status | role | absence | rest |
|---|---|---|---|---|---|---|---|
| targets | +0.03 | +0.01 | +0.01 | -0.02 | **+2.14** | +0.13 | +0.04 |
| rec yds | +0.15 | +0.18 | +0.02 | +0.02 | **+1.17** | +0.07 | +0.05 |
| pass att | +0.08 | +0.04 | -0.03 | -0.14 | **+0.94** | -0.05 | +0.01 |
| carries | +0.08 | +0.07 | +0.37 | +0.05 | **+3.38** | +0.29 | +0.08 |

Consistent in ranking and conclusion (role is the only large source; script, weather, QB, status, absence, rest stay at or below about 0.4%), but shuffling gives 2-9 times the removal numbers for role: the role information is largely redundant with the EW share history and vacated-share
renormalisation that stay in the baseline when the corrector group is removed, so removal measures the *unique incremental* value, shuffling the *reliance of the fitted model*. Neither supports the claim that absence information is worthless: the teammate-absence renormalisation (`beta`) stays inside mu0 in the 'drop_absence' variant, so that row only removes the corrector's absence features. The report's wording
"within +-0.1%" should read "incremental to the EW-share baseline, via the corrector". **Oracle bounds**: realised final margin/total adds 0.4-3.5% (variant uses actual scores, an upper bound, not forecastable); realised inactive set 0-0.5%. **Weather noise**: the simulation (wind sd 3 mph on observed wind, 10% flipped cold flag, one draw per game, features noisy in training as well as test) is a mild assumption, but moot: observed weather itself is worth only 0-0.18%, so no noise level can change the conclusion; no archived NWS forecasts exist.
Not rerun: removal ablations on validation, the other three stats' shuffles, the oracle variants.

## (c) Opponent adjustment (E50)
Pooled -0.07% [-0.00045,-0.00005]; the lab's Holm table (rec yds 0.27) reproduces. Leakage: scrambling every outcome of games from 2023-10-01 in the oppstate inputs changes **no** state of the 6,046 earlier defence-games (30 columns; later states changed by up to 1,801, so powered). State is recorded before the game's own update. Shrinkage k and half-life chosen on 2018-2021 only. Verdict stands: real, tiny, far below the minimum.

## (d) Dependence (E51, E52)
- Own rescoring: E51 simulator minus independence -0.0677 [-0.0734,-0.0615] (= Phase III E31), copula minus independence -0.0666, simulator minus copula -0.0012 [-0.0019,-0.0005]. E52 Gaussian copula minus independence -0.3064 [-0.3122,-0.3006] pooled; per pair as in the lab (rec x yds -0.384, carries -0.315, pass att -0.216, targets x rec -0.395, targets x yds -0.255, QB x top receiver -0.087, QB att x RB1 carries -0.0085 [-0.0152,-0.0017], WR1 x WR2 0.000).
- **Randomised PIT.** Procedure is sound: ties are jittered uniformly between the neighbouring knots, tails uniform, one draw (seeds 7 / 11 / 5 / 100+season); marginals of the saved test PITs are near uniform (KS 0.010 to 0.052; the largest deviations are carries and QB x RB1). The jitter is independent noise, so it dilutes rather than inflates dependence and the walk-forward rho is fitted on the same randomised cells, which keeps train and test consistent. Not bias but not zero either: one randomisation draw is not averaged (immaterial against effects of 0.2-0.4 nats). I did not rerun the PIT with new seeds: the PIT inputs need the full R table and the simulator q39 files (not rerun).
- **Is the 16-cell log score proper for the joint?** It is a proper score for the categorical cell outcome, with the PIT transform common to all candidates, so it ranks dependence structures *given the marginals*. It is not proper for the original joint: it ignores the marginals' calibration and everything inside a cell (the lab adds the energy score of the standardised bivariate, which agrees in sign on every pair with real dependence). Fine for the claim made.
- **Same-player mechanical dependence** (receptions x yards, targets x receptions, carries x yards, attempts x yards) dominates the headline; independence is a strawman and a copula is the right floor. A Gaussian copula cannot encode receptions <= targets. The mixture adds <= 0.0065.
- **L1 2008-11** (one look, `l1_dep_look_done.json`; frozen 00:09:09, look 00:09:22; code hashes match): 4 of 5 pair types replicate at Holm 0.00125. **Targets x receptions is genuinely not replicated** (+0.036 [-0.126,+0.228]; in-window rho 0.54 vs frozen 0.84) and the author's explanation (targets only from 2009, 1-2 training seasons) is plausible but untested; I also note `fillna(0)` turns missing 2006-08 targets into zeros inside the EW state. Mild contamination: the marginal bins used to compute the 2012-17 PITs (and hence the frozen rho) were trained on seasons including 2008-11. Only marginals, not dependence, see the look window; judged negligible. Status: Replicated, scoped to the four pairs; E52 mixes L0 pairs that were not in L1 (targets x yards, QB att x RB1, WR1 x WR2), which are not covered.

## (e) Key-number reweight (E53)
- **Replicates exactly** from the saved pmfs: -0.1667 [-0.2044,-0.1286] (week, game and season clusters, widest), 2000 -0.131, 2001 -0.183, 2002 -0.185; vs five-key -0.0606 [-0.0826,-0.0374]; Skellam identical to the Gaussian.
- **Leakage (perturbation).** I scrambled the scores of all games from 2003 and re-ran the frozen-theta QB-less filter: predictions for all 1,044 games of 1999-2002 are bitwise unchanged (later ones moved by up to 7.4 points). No 2000-02 outcome enters the reweight or any tuning; the ratios were fitted only on 2008-17 predictions; 2003-05 are not used in Phase IV. (Phase III used 1999-2005 as filter burn-in: outcomes updated states, never scored.)
- **Freeze order.** keynum.py written 00:00:03, ratios 00:00:05, freeze 00:00:48, look 00:00:56, guard file written; hashes re-verified today.
- **Fairness.** The Gaussian's `s_m` (12.70) is the optimum of 2008-17 log score on a 0.6-1.6x grid; the 2000-02 residual mean (-0.07) and sd (13.4 vs 13.7) are as in the fit window, so the gain is not a dispersion or bias repair. Evaluation is out of sample. Skellam is not an independent competitor (identical to the Gaussian to 6e-5). The five-key model explains 0.106 of 0.167 nats.
- **Interpretation.** "Recalibration of lattice-blind Gaussians" is correct: it changes exact-margin log scores and key-number pmfs, not win probability (+0.0002) and CRPS by 0.18% (-0.0137 [-0.0264,-0.0008]). Do not describe it as a better game model. Caveats: three seasons / 63 week-clusters; rule drift (|3| = 16.7% in 2000-02 vs 14.1% 2008-17 and 15.5% 2022-26; non-overtime 12.1% vs 10.1% in 2008-11 vs 9.1% 2012-14; sudden-death overtime until 2012 puts 74-80% of OT games on exactly 3 vs 56-58% after 2015; PAT rule 2015; the fit window straddles all). The ratio under-represents the 3-point cliff of the older era (14.2% vs 16.7%), so the era effect is real but the replication shows the texture persists.

## (f) Pre-registration, freeze order, multiplicity
- Order: val caches 23:57:53; prereg 23:58:22 (no test number before it); first test cache 00:00:22; **FROZEN_info.md 00:00:46 (24 s after the test job started)**; keynum freeze 00:00:48 -> look 00:00:56; dep freeze 00:09:09 -> L1 look 00:09:22 (the L0 dependence test, 00:03:07, precedes its freeze by 6 minutes but follows the prereg). I re-hashed every file in the three FROZEN lists: **all match today**, and all hashed file mtimes precede the test start, so the test saw the frozen code; the late freeze is a procedural defect, not a substantive one.
- `n_variants_tried` = 1011 omits the 486 evaluations of the superseded first tuning run (1,497 or more); STATE.md and the report say both were counted; the sum 696+112+182+21 shows otherwise. Does not change any verdict.
- Holm: three families of 7 (P1, P2, P3), 8 pair types, 3 comparisons. With widest-cluster p-values P1 pass attempts is 0.021 (7) and 0.054 (all 21). Minimum effects: 1% (E42-E49), 0.5% (E50), 0.003 (E51), 0.005 (E52), -0.02 (E53); all applied correctly in the statuses above.
- Each verdict's "Rejected" for E42-E46, E48 means the pre-registered benefit (>= 1% for the simulator) is excluded by the CI; E42 and E48 are really no-difference results (E48's CI is +-0.4).

## (g) Leakage by perturbation
Opponent states (above) and the QB-less filter 1999-2002 (above): both unchanged to 0.0. The player-level EW states, team volume and row attachment were covered by the Phase III `leak.py` (read in Phase III and judged adequate) and the volume model here is walk-forward (`vol_walkforward`, seasons < s). Not re-perturbed by me this time: `prep_all` features (margin, pre-game points, qb change/out, status, depth, snap states). Their pre-game nature was traced in Phase III; they are unchanged code. The sources of pre-game information (Friday report, depth chart) remain the final report, and the 'snapshot timing' question cannot be answered from stored data (author states this).

## Defects and issues (ranked)
1. Tuning budget asymmetry (ctx 1,182 evaluations vs structural 2): the headline "information parity removes the simulator's edge" is stated with more force than the design supports.
2. E47 Holm quoted from date/game clusters only (0.002); with the player cluster 0.021 and 0.054 over the pre-registered 21; ctx worse than tuned on test; Phase II primary still better. Status Preliminary -> Inconclusive.
3. FROZEN_info written 24 s after the test job began (procedurally outside protocol; no code or config changed).
4. `n_variants_tried` 1011 excludes the superseded tuning run (486), contrary to the text.
5. Removal-based ablations understate role and absence value (redundancy with EW shares and beta inside mu0); report wording "within +-0.1%" should be "incremental".
6. E52/L1: targets x receptions not replicated; L1 `fillna(0)` for missing early-season targets; marginal bins of the frozen-rho PITs include L1-window outcomes; L0 pairs targets x yards, QB att x RB1, WR1 x WR2 not in L1.
7. E40 is not a season forecast (later-game probabilities already condition on realised results; 2022 has 28 and 2025-26 have 30 team-seasons); ssm uses the oracle starting QB.
8. Independence comparator in E52 is a strawman for same-player pairs (author acknowledges; E51 compares to a copula).
9. Seen seasons (L0) for all but the two L1 looks; no Validated possible.

## What I did not rerun
The ctx and opponent tuning (808 + 486 evaluations), the 203 variant CRPS caches, the Phase III structural simulation, validation ablations, shuffle ablations for receptions/rush yds/pass yds, the L1 box-score pipeline and the PIT reseeding (needs the full R table), the L0 `prep_all` perturbation, and the energy-score code. Everything else above was computed by me from saved predictions or by re-running the real filter/state code on perturbed inputs.

## Reproduce
`uv run python -m labs.audit.phase4.<rescore_nfl4|dep_rescore|keynum_light|keynum_audit|leak_opp|shuffle_abl|write_records>`
