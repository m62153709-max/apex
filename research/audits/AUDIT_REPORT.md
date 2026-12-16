# Independent scientific audit, 2026-12-13

Scope: 38 experiments (BB-E01..08, NFL-E01..09, MLB-E01..07, INT-E01..04, TEN-E01..10).
**Not audited:** the MATH-E* experiments, which appeared during the audit and are outside the assignment. The
leaderboard lists them with their authors' statuses.

Verdicts: **11 Validated, 13 Replicated, 5 Inconclusive, 9 Rejected.** Per-experiment files: `research/audits/<ID>.json`.
Validated is a statement about the pre-registered comparison only. It is not evidence of beating a market, and
nothing here is betting advice.

## What was done
- **Reruns.** All 38 experiments' predictions reproduced exactly (max absolute difference 0) in a copy of the repo.
  No lab code or result was edited. Basketball and baseball started from cached raw files; tennis experiments and
  iid tests used the lab's feature tables (the feature pipeline was rerun separately, without a table comparison).
  Downloads were not repeated. Metadata differences on MLB reruns are the `report.py` post-processing step.
- **Leakage tests** (`labs/audit/leakage.py`): results on or after a date D were randomised; earlier features did not
  change (NFL, MLB games and PA, NBA/NCAAM ratings, schedule and availability, both injury feature sets). One
  exception: NFL `lg_pts` uses earlier-listed games of the same day, including concurrent kickoffs (11 rows,
  weight 0.008, immaterial). BB player features and the NFL player frame were reviewed by reading only.
- **Independent reimplementations** (no lab feature code): `labs/audit/{nba,nfl,mlb,tennis,others}.py`.
- **Multiple testing** (`labs/audit/family.py`): Holm, FWER 0.05, over all 38 primary tests, two-sided,
  date-clustered robust p-values, with a week-clustered sensitivity. Benjamini-Hochberg q is also recorded.
  All primaries with a negative delta and p < 0.05 pass BH; Holm removes BB-E01, NFL-E02, NFL-E04, INT-E01,
  INT-E02 and TEN-E09. Secondary comparisons, ablations and hypothesis-level claims are not covered.

## Priority claims (test period, loss difference; negative is better)
| Claim | Lab | Independent | Verdict |
|---|--:|--:|---|
| NBA team win (BB-E01) | -0.0048 | -0.0067 [-0.0092, -0.0043] | Replicated (lab test fails Holm) |
| NBA team margin CRPS (BB-E02) | -0.093 | -0.088 [-0.115, -0.062] | Validated |
| NBA injury report, win (BB-E08) | -0.0035 | -0.0057 [-0.0086, -0.0027] | Replicated |
| NBA injury report, win (INT-E03, over Elo) | -0.0144 | -0.0071 [-0.0102, -0.0040] | Replicated, about half the size |
| NFL injury report, win (INT-E01) | -0.0069 | -0.0066 vs Elo; -0.0031 [-0.0071, +0.0007] with QB in baseline | Inconclusive |
| NFL starting QB (NFL-E04) | -0.0073 | -0.0096; -0.0030 (ns) using previous-game starter | Replicated |
| MLB starting pitcher (MLB-E01) | -0.0026 (full model) | -0.0011 to -0.0016 for the starter, CI includes 0 | Inconclusive |
| ATP logistic vs Elo (TEN-E01) | -0.0244 | -0.0175 vs stronger Elo | Validated, smaller |
| WTA logistic vs Elo (TEN-E02) | -0.0187 | -0.0103 vs stronger Elo | Replicated |

## Main findings
1. **Weak baselines inflate several effects.**
   - Tennis: against a stronger Elo (games-margin aware, tuned on validation, calibrated) 72% (ATP) and 55% (WTA)
     of the gain survives. Against that Elo plus rank, points and age, ATP keeps -0.0057 and WTA -0.0027 (below
     the 0.003 threshold). The gain is present in first-round matches and where both ranks exist, so it is not a
     within-tournament ordering artefact.
   - NFL-E05: -0.72 CRPS points over a constant, but only -0.125 over an Elo-linear model.
   - MLB-E03: the Poisson baseline scores no better than a coin flip. NegBin beats it; a simpler independent NegBin
     does not clearly beat the constant base rate.
2. **Injury gains.** NBA holds under independent code, several cutoffs (60 min, 6 h, 24 h) and a shuffled-feature
   placebo (zero). It shrinks with a better baseline and earlier cutoff. NFL mostly overlaps with knowing the
   starting QB, adds nothing measurable over the closing market, and the margin gain exists in one of three seasons.
3. **Retrospective injury archives.** Listed-Out players played 0.0-0.2% of the time and Questionable 53% (NBA) and
   66% (NFL), consistent with genuine pre-game reports. This cannot prove publication times; only prospective
   archiving can.
4. **Announced starters.** NFL schedule QB equals the first dropback passer in 99% of games. MLB uses the actual
   starter. Without that knowledge the NFL QB gain is not significant, and an MLB rotation average adds nothing.
5. **Observed weather** feeds NFL totals (about 20% of the gain), MLB run models and HR physics. These are upper
   bounds for what a forecast would give.
6. **Conditioning on appearance** (BB-E04/05, NFL-E08/09): effects replicate but these are not pre-game forecasts.
7. **Post-test amendments** are disclosed (basketball cutoff and text, NFL-E08 population filter). The NFL-E08 fix
   moved the effect from -1.84 to -2.15. I saw no sign of model selection on test. File timestamps and
   preregistration order cannot be verified without version control.

## Ledger
`ledger.verify()` passes: 76 records, no duplicates, no recorded outcomes. Every record was generated 11.6 to 189 h
before its event, `information_cutoff <= generated_at`, and every start time matches the cached source schedule.
- The 17 NFL rows use gradient boosting (NFL-E03, Rejected against logistic on test). This follows the registered
  rule. Do not edit them; a new `model_version` should use `logit_full` or say the component is Rejected.
- The NFL and basketball forecasts exclude injuries.

## Defects to fix (reported, not changed)
- `apex/ledger.py`: `record()` spreads the caller's dict over `generated_at`, `seq` and `prev_hash`, so a caller
  could backdate. The duplicate check runs outside the file lock. `verify()` checks neither generation time
  against event start nor tail truncation. Set protected fields after the caller's fields, and anchor the head hash.
- `apex/scoring.py`: a continuous model without sigma would be compared as MAE minus the baseline's CRPS. No current
  experiment is affected. Discrete outcomes are scored with a Gaussian approximation.
- `apex/metrics.py`: bootstrap p is floored at 1/4000 and date clustering ignores team-level dependence across
  dates; several INT intervals widen materially with week clusters.
- `apex/data.py`: a cached file with no manifest line is accepted silently and never re-recorded.
- MLB `pa.league` back-fills early or empty rate windows from later days (warm-up and rare pitcher-batting rows).
- Hypotheses INT-H04 and H07 rest on post-hoc comparisons. My rescoring of H04 (role weights vs count) gives
  -0.0046 [-0.0095, +0.0001]; H04 should not be Preliminary.

## Data and access
- **Raw NBA deletion:** a basketball agent ran `rm -r` on `data/raw/nba` and some manifest lines were reported
  lost. Now every file in all five manifests exists, matches its SHA-256, and no file lacks a line. NBA fetch times
  cluster on the day of the audit, and predictions reproduce from the current files. Whether the current files equal
  the originally downloaded ones cannot be proven.
- **Tennis:** data are TennisMyLife website CSVs, non-commercial research terms only, which also restricts derived
  product use. The tennis lab queried the robots-disallowed `/api/data-files` once (its own report); the audit did
  not query it. WTA 2015 serve totals agree with the mirror in only 53% of matches (training period). The mirror is
  not independent of official records.

## Required to move Replicated or Inconclusive results up
Archive injury reports and announced starters with retrieval time; preregister stronger baselines (tuned Elo, QB or
starter aware); use forecast weather; model appearance unconditionally; confirm on data not yet seen (the ledger).

## Reproduce
`uv run python -m labs.audit.{nba,nfl,mlb,tennis,others,leakage}`, then `...family`, `...verdicts`,
`uv run python -m apex.scoring`. The audit's own models are simplified and were not preregistered; they test whether
an effect exists, not its exact size. Some were written after the lab results were known.

---

# Phase II audit, batch one (2026-12-15)

Scope: BB-E09..E18, TEN-E11..E16, INT-E05..E09, REP-E01..E07 and E20..E25 (34 experiments), the fourteen
replication write-ups, and the basketball, tennis and intelligence prospective plugins. **NFL and MLB Phase II were
not audited.** The leaderboard shows them with author statuses.

Verdicts: **10 Replicated, 17 Inconclusive, 7 Rejected, 0 Validated. Nothing is marked Validated**: every retrospective test block had been seen.
Per-experiment files: `research/audits/<ID>.json`. Nothing here is betting advice.

## Verdicts
| Experiment | Claim (test, primary minus baseline) | Fairer or independent check | Verdict |
|---|--:|---|---|
| BB-E09 play probability (log loss) | -0.0710 | -0.0233 vs logistic with absences | Replicated, a third of the size |
| BB-E10 points (CRPS) | -0.065 | -0.028, minimum 0.03 | Inconclusive |
| BB-E11 rebounds | -0.0214 | -0.0116, minimum 0.01 | Replicated (narrow) |
| BB-E12 assists | -0.0146 | -0.0077, minimum 0.008 | Inconclusive (narrow) |
| BB-E13 threes made | -0.0060 | -0.0033, minimum 0.003 | Replicated (narrow) |
| BB-E14 three attempts | -0.0229 | -0.0116, minimum 0.008 | Replicated |
| BB-E15 minutes | -0.127 lab, -0.174 properly weighted | -0.101, minimum 0.10 | Replicated (narrow) |
| BB-E16 points+rebounds+assists | -0.0112 | below minimum, worse on players who appeared | Inconclusive |
| BB-E17 team win, roster | -0.0117 | -0.0064 own model over injury adjustment | Replicated |
| BB-E18 team margin, roster | -0.157 | -0.113 own model over context | Replicated |
| TEN-E11, E12 winner | -0.0010, -0.0006 | below minimum 0.002 | Rejected |
| TEN-E13, E14 total games | -0.062, -0.032 | -0.018, -0.011, minimum 0.03 | Inconclusive |
| TEN-E15, E16 deciding set | -0.0032, -0.0033 | -0.0005, -0.0008, intervals include 0 | Rejected |
| INT-E05 forecast wind, NFL totals | -0.091 | -0.078 own code; fails Holm; worse in 2024 | Inconclusive |
| INT-E06..E09 late news, expected QB | intervals include 0 | | Inconclusive |
| REP-E01 NBA rest | MSE -1.54 | -1.80 own code | Replicated |
| REP-E05 NFL market calibration | -0.081 | -0.081 own code | Replicated (benchmark) |
| REP-E20 batting shrinkage | -0.0078 | MSE -0.00126 own code, same | Replicated |
| REP-E24 weighted Elo | -0.0049 | -0.0004, +0.0004 with tuned K (own code) | Rejected |
| REP-E22, E23 | +0.0001, -0.0004 | | Rejected |
| REP-E02, E03, E04, E06, E07, E21, E25 | small or interval includes 0 | | Inconclusive |

## What was done
- **Reruns.** Lab modules were rerun in an isolated copy (raw data shared read-only by symlink). Predictions reproduced exactly (max difference 0) for BB-E09..E16, INT-E05..E09, REP-E01..E07 and REP-E20..E21
  (`b1_rerun.json`, `b1_rerun_players.json`). **Not rerun when this was written** (slow modules still running):
  BB-E17/E18, TEN-E11..E16, REP-E22..E25; their audit files say so and rest on rescoring and code review. No researcher code or result was edited.
- **Rescoring** (`b1_rescore.py`): all reported losses reproduce, except that the quantile "CRPS" is mis-weighted (below).
- **Leakage** (`bb_leak.py`): all results from 2025-12-15 on were randomised and 30% of player rows dropped. The
  candidate set and every participation and minutes feature for 454,583 earlier or same-tip rows were unchanged.
  Only opponent-allowance features moved, by at most 0.003, at concurrent games. WOWY ratings were unchanged.
  Listed-Out players played 0.1% of the time, Questionable 52%. No post-tip leakage was found.
- **Pre-registration.** For basketball, file and log times show the amendment (traded-player duplicate row) preceded
  the first completed test run; the log of the crashed run before it printed no test metric. For tennis the order is
  consistent but minutes apart. Without version control none of this is verifiable.
- **Multiplicity.** Holm over the 34 batch-one primaries. Basketball, tennis E13-E16 pass; TEN-E11, E12, INT-E05,
  REP-E03 and E21 do not. Secondary targets, ablations and horizons are not corrected.
- **Not independently reimplemented:** BB-E11..E14 and E16 (rerun and baseline check), TEN-E11/E12, INT-E06..E09,
  REP-E02, E03, E04, E06, E07, E21, E22, E23, E25 (code review and rerun).

## Replication write-ups
Source re-read by the auditor and headline original numbers matched: LIT-007, 008, 016, 019, 027, 033, 055, 069,
A01, A02, B01, B02; LIT-052 (sigma, gamma, home advantage). LIT-067: the paper's match count and qualitative
conclusions were checked; **its results table uses a font encoding I could not decode, so those numbers are not
verified.** LIT-019 and A01 were read through the web; the others from the cached PDFs.

| ID | Author verdict | Auditor |
|---|---|---|
| LIT-007 | partially | Supported |
| LIT-008 | reproduced (simulation); sport partially | Supported; the sport result is inconclusive |
| LIT-016 | reproduced | Supported |
| LIT-019 | partially | Supported; the step-term estimates from the lineup sensitivity file must not be used |
| LIT-027 | reproduced | Supported |
| LIT-033 | reproduced | Supported |
| LIT-052 | reproduced (NFL) | Supported, with the marginal calibration rejection 2006-2015 it discloses |
| LIT-055 | reproduced (model results) | Supported; spreads not testable |
| LIT-067 | partially | Plausible; paper table not verified |
| LIT-069 | partially | Supported, and confirmed independently; the REP-E24 status was wrong |
| LIT-A01 | partially | Supported |
| LIT-A02 | reproduced | Supported |
| LIT-B01 | reproduced (fit); forecasting partial | Supported; the forecast part is inconclusive |
| LIT-B02 | reproduced | Supported for the three-outcome score; the stored binary record is inconclusive |

LIT-A01, A02, B01 and B02 are missing from `research/literature/papers.json`. LIT-070 there cites arXiv 2010.11187
as Kovalchik; that paper is Szczecinski's G-Elo.

## Prospective plugins (dry runs; ledger checksums unchanged)
- **Basketball** (nba-v2.1, ncaam-v2.0): 149 records (18 NBA games, 78 NCAAM games, 53 NBA players in two games).
  All pass the ledger's own validation; keys unique; quantiles monotone; `information_cutoff` follows the inputs;
  player records only for teams with a submitted report. Live disagreement with the injury-only model (mean 0.049)
  matches the backtest (0.049), so no sign of train/serve skew. Run time about 10 minutes.
- **Tennis** (tennis-v2.0): returns `[]` today. With a synthetic schedule it produced two valid records.
- **Intelligence**: returns `[]`; appended rows carry `retrieved_at`, none has `published_at` after it. One source
  (`nba_lineups`) returned HTTP 404.

No leakage or contract failure blocks a run. Fix these first, in order:
1. **Audit status text.** Basketball and tennis records hardcode "unaudited". The ledger is append-only, so text
   written now is permanent and will be wrong. Read `research/audits/<ID>.json` at forecast time.
2. **Tennis games are never scored.** `apex/reconcile.py` handles NBA, NCAAM and NFL only. Add tennis before the
   first tennis record, or records will sit unresolved (total-games fields also need scoring code).
3. **Rejected or Inconclusive components in forecasts.** Tennis records publish `p_deciding_set` (Rejected) and
   total games (Inconclusive) from `ss_anchored`; say so in `limitations`. Basketball points, assists and PRA
   come from Inconclusive experiments; say so.
4. **Player horizon.** Player models were trained and tested on the report 1 hour before tip but are applied about
   a day ahead (submitted-report rate 97-99% at 1 h, 74-78% at 24 h). Label these forecasts and score them by
   horizon. Player records also carry only `experiment_id` BB-E10 although they use BB-E09..E16.
5. **Unpinned injury snapshot.** The research pipeline reads the newest `injury_report_2027__*` file, so reruns
   change as snapshots arrive (10 rows on 2026-12-13 games changed during this audit). Pin the file per experiment.

## Other defects (reported, not changed)
- `apex/metrics.py` `quantile_crps_each` averages pinball loss over unequally spaced levels with equal weight. This
  is not CRPS. It affects every quantile experiment (BB-E15, and check NFL Phase II before auditing it). Weight by
  level spacing or rename the metric.
- Weak baselines again: basketball player baselines ignore teammate absences; tennis E13-E16 baselines lack the
  primary's win probability; BB-E17/E18 baselines lack the injury term. Pre-register the strongest simple model
  that has the same information.
- Replication records with hardcoded statuses that do not follow their own intervals (REP-E24, E25); REP-E01 and
  E03 pre-register MSE but the scorer reports CRPS.
- The opponent-allowance and league-average features include concurrent games (immaterial).

## Reproduce
`uv run python -m labs.audit.phase2.<b1_rescore|bb_leak|bb_baseline|bb_replicate|ten_baseline|int_replicate|rep_replicate|verdicts_b1>`

## Phase IV NFL player workstream (2026-12-16)
Full audit in `research/audits/AUDIT_PHASE4_NFL.md`, records `research/audits/NFL-E{40,42..53}.json`. 0 Validated; Replicated: NFL-E52 (L1 2008-11, four of five pair types) and NFL-E53 (L1 2000-02, key-number reweight, clean);
Inconclusive: E40, E47 (downgraded from Preliminary), E49, E50, E51; Rejected: E42-E46, E48. Defects: baseline tuned with ~1,180 evaluations vs 2 for the simulator; FROZEN_info written 24 s after the test job started (hashes match);
n_variants_tried omits the 486-evaluation superseded tuning run; removal-based ablations understate role/absence value.

## Addendum 2026-12-16: Phase IV NBA player workstream (BB-E59..E65)
See `research/audits/AUDIT_PHASE4_NBA_PLAYER.md`. Replicated (scoped, seen seasons): BB-E59, BB-E60, BB-E65. Inconclusive: BB-E61, BB-E63 (points survive, 3PM refuted by a handicapped baseline), BB-E64. Rejected: BB-E62. Nothing Validated.
