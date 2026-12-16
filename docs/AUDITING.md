# Independent auditing

The audit is the part of APEX that is meant to stop the lab fooling itself. A separate agent role, `apex-auditor`
(`.claude/agents/apex-auditor.md`), has a standing mandate: *find leakage, overfitting and reproducibility failures;
independently replicate; reject any finding.* It never audits its own models, does not edit lab code, and writes only to
`labs/audit/` and `research/audits/`. Nothing in this repository is "audited by a human statistician"; the auditor is a
Claude Code agent with a different brief, working from the saved predictions and the code. That is a real independence of
process and code, not independence of the underlying model family, and readers should weigh it accordingly.

## 1. Statuses

| Status | Who sets it | Meaning |
|---|---|---|
| Proposed, Data unavailable, In development | author | Not yet tested. |
| Preliminary | author | The pre-registered comparison beat its baseline by at least the minimum effect on validation-selected specs and test; not yet audited. |
| Inconclusive | author or auditor | The effect is below the pre-registered minimum, or the interval includes zero, or it fails multiplicity control, or it depends on a weak comparator. **A statistically significant gain below the minimum is Inconclusive.** |
| Rejected | author or auditor | The challenger is not better than the baseline, or is worse, or its gain is confirmed to be below the minimum with the interval excluding it. Negative results are kept. |
| **Replicated** | auditor only | The auditor reproduced the pre-registered comparison from saved predictions with *their own scoring code*; the widest-cluster interval is below zero; the point effect is at or beyond the minimum; Holm holds in its family; no leakage was found; and the effect survives the auditor's stronger comparator. |
| **Validated** | auditor only | See section 2. |

Hypotheses have their own status field (the lab's own, not individually audited; the sport exports say so).

### 2. Replicated versus Validated

- **Replicated** says: *on data the lab had already looked at, this result is real and not an artefact of leakage, a metric
  bug or a weak baseline.* It is a statement about the retrospective comparison.
- **Validated** is reserved for evidence the lab could not have influenced. Under the Phase III holdout protocol only the
  prospective ledger (L2) can support it (`research/PROTOCOL_HOLDOUT.md`), and no experiment has reached it under that rule. The Phase II and Phase III audits (2026-12-15) say so
  explicitly: "Nothing can be Validated: every test season was seen."
- **A caveat the reader should know.** The Phase I audit (2026-12-13), run before the holdout protocol existed, assigned the label
  *Validated* to 11 experiments (BB-E02, E03, E06, E07; NFL-E01, E05, E06, E07; MLB-E02, E03; TEN-E01). The audit text is explicit
  that "Validated is a statement about the pre-registered comparison only. It is not evidence of beating a market"; several
  carry narrow qualifiers in their audit note (for example "against a trivial baseline", "only as NegBin versus Poisson
  calibration", "quote -0.018 or smaller, not -0.024"). Under the stricter rule later adopted, none of these would be labelled
  Validated. The leaderboard still shows the Phase I label, and `ops/release/stats.py` counts it separately. **No model in
  this repository is prospectively validated.**

## 3. What the auditor does

For each batch (Phase I, II and III, by sport) the auditor:

1. **Reruns.** Where compute allows, reruns the lab's `run_command` in an isolated copy (raw data linked read-only) and
   compares saved predictions. In Phase I all 38 experiments reproduced exactly (max absolute difference 0); in the Phase II mathematics audit all 24 prediction files and `results_sim.json` reproduced exactly.
   What was *not* rerun is listed in each report (for example the NFL structural simulation, multi-hour dynamic fits).
2. **Rescoring.** Recomputes every primary delta from saved predictions with its own scorer: log loss, closed-form Gaussian
   CRPS, discrete CRPS, level-weighted pinball CRPS; day, ISO-week, game and player/tournament clusters; keeps the widest
   interval. All headline numbers in each Phase III report reproduced to the printed digits.
3. **Leakage tests by perturbation.** Randomise or shuffle outcomes after a cut date, rerun the real feature and filter code,
   and require that all earlier outputs are unchanged (and show the test has power by confirming later outputs move). Applied to
   NFL, MLB games and plate appearances, NBA and NCAAM ratings, schedule and availability features, injury features, the
   Kalman and Elo filters, tennis filters, additive quantile regression, and conformal calibration.
4. **Independent re-implementations** (`labs/audit/*`) that do not import lab feature code: Elo and logistic baselines, Kalman
   filters, NFL baselines, a boosted participation baseline, Markov-chain and uncertainty mixtures.
5. **Stronger comparators.** Re-tunes the baseline harder (wider grids, extra evaluations, more information) and reports the
   challenger against it. The comparators were chosen after the lab results were known and are not pre-registered; they show how
   much of an effect depends on the baseline, not its exact size.
6. **Multiplicity.** Holm (and Benjamini-Hochberg) over the family, both the registered family and the one actually run.
7. **Order and counts.** Checks that the pre-registration file time precedes test artefacts, frozen hashes recompute, and
   `n_variants_tried` reconciles with logs. Without version control during the experiments, this rests on file times.
8. **Metadata and claims.** Checks that prose claims in reports match the numbers, and lists defects.
9. **Prospective plugins.** Reviews plugins before they record (hash coverage, replay equality, fallbacks, no look-ahead).

Verdicts are written to `research/audits/<ID>.json` (`status`, `replicated`, `method`, `checks`, `issues`, `note`,
`audited_at`) and summarised in `research/audits/AUDIT_*.md`. `apex.scoring` reads the audit record and puts the auditor's
status on the leaderboard, replacing the author's.

## 4. Verdict tallies

Generated by `python ops/release/stats.py` from the audit files; the README block shows the current table. At the time of
writing: Phase I (62 experiments) 11 Validated (see the caveat above), 15 Replicated, 11 Inconclusive, 25 Rejected; Phase II
(58): 22 Replicated, 28 Inconclusive, 8 Rejected, 0 Validated; Phase III (71 experiments, 0 Validated, 10 Replicated, 38 Inconclusive, 23 Rejected): the NFL, MLB and tennis batch (33 audit files) gave 4
Replicated, 14 Inconclusive, 15 Rejected; basketball gave 2 Replicated (BB-E19, BB-E57) and 21 Inconclusive; mathematics gave 4 Replicated, 3 Inconclusive and 8 Rejected
(see `AUDIT_PHASE3_BASKETBALL.md` and `AUDIT_PHASE3_MATH.md`).

**Phase IV** (audits of 2026-12-16; counted from `research/audits/*.json`): 20 experiments audited, 0 Validated, 5 Replicated, 8 Inconclusive, 7 Rejected. NFL player workstream (NFL-E40, E42 to E53; there is no E41; 13 audit files): 2 Replicated (E52 scoped to four of five pair types, E53), 5 Inconclusive (E40, E47, E49, E50, E51), 6 Rejected (E42 to E46, E48). NBA player workstream (BB-E59 to E65, 7 files): 3 Replicated (E59, E60, E65, all scoped, retrospective), 3 Inconclusive (E61, E63, E64), 1 Rejected (E62). Statuses the auditor changed: BB-E62 Inconclusive to Rejected (every test misses the 0.5% minimum), NFL-E47 Preliminary to Inconclusive (Holm 0.054 once the player cluster is used), BB-E63 Preliminary to Inconclusive. The NBA live data layer audit (`AUDIT_PHASE4_NBA_LIVE`) is an integration review, not a model verdict: *approved to wire* with four conditions, and no model status changed. The Phase IV MLB (MLB-E26 to E29) and tennis (TEN-E27, E28) experiments are **not yet audited**; they carry author statuses only and are not in the tallies above. Where an author status was changed, the audit report says why (for example NFL-E28 and E31 Preliminary to
Inconclusive; MATH-E40 Preliminary to Inconclusive; MATH-E26 Rejected to Inconclusive).

## 5. Leakage and integrity checks by data type

| Area | Check | Result |
|---|---|---|
| NFL player and state features | permute outcomes after a cut date; `merge_asof` with `allow_exact_matches=False` | clean; one tiny same-day concurrent-kickoff issue in `lg_pts` (11 rows, weight 0.008, immaterial) in Phase I |
| NBA/NCAAM ratings, schedule, availability | future perturbation | clean |
| MLB games and PA | future perturbation; suspended-game audit | **leak found and fixed** (below) |
| Kalman and Elo filters | randomise outcomes from test boundary; reproduce saved predictions from saved parameters | clean (max diff 0) |
| Tennis filters | flip winners, ranks, ages, scores of all 2024+ matches | clean (power 8 to 9 logits) |
| Basketball Phase III (minutes, perf, lineup, NCAAM) | randomise outcomes after 2025-12-15 | clean (454,583 rows unchanged); one genuine look-ahead in `rapm.Data.sigma2` (all months incl. test) |
| Conformal and additive QR | validation block ends before test; shuffle later outcomes | clean |
| Injury archives | played rates by listed status (Out played 0.0 to 0.2%) | consistent with genuine pre-game reports, but publication time cannot be proven retrospectively; only prospective archiving can |

## 6. Defects the audits found

Every defect below was reported to the authors; the auditor does not edit lab code. "Fixed" means a later change, usually with a
regression test (`tests/test_audit_defects.py`, `tests/test_mlb_suspended.py`, `tests/test_math_phase3_lib.py`).

**Core infrastructure (`apex/`)**

| # | Defect | Status |
|---|---|---|
| 1 | `ledger.record` let the caller set `generated_at`, `seq` and `prev_hash` (backdating); duplicate check outside the lock; no tail-truncation detection | fixed: protected fields set by the ledger, anchors, generation-before-start check |
| 2 | `record_outcomes` accepted results for events that had not started; first record permanent | fixed |
| 3 | Ledger guards were `assert`s (stripped by `python -O`) | fixed: `LedgerError` |
| 4 | MAE of one model compared with CRPS of another | fixed: scorer refuses mixed losses |
| 5 | `pmf_scores` clipped outcomes to each model's own support; negative counts wrapped | fixed: real-outcome CRPS, `ValueError` on negatives |
| 6 | `fetch` could freeze an empty download; adopted cache files not protected | fixed |
| 7 | `integrity.verify` trusted the last manifest line, so an appended line re-baselined a changed file | fixed: first record is the baseline; pinned versions checked |
| 8 | One unparseable timestamp aborted a whole batch | fixed: per-item refusal |
| 9 | Quantile CRPS weighted unequal levels equally | fixed 2026-12-15; earlier quantile CRPS not comparable |
| 10 | Bootstrap p floored at $1/n_{\text{boot}}$; date clustering ignores cross-date team dependence | documented limitation |

Remaining by design: anchors are not themselves chained, and are only protective if committed somewhere external.

**Data and leakage defects in research code**

- MLB `pa.league` back-filled early windows from later days (Phase I; fixed in Phase II rates).
- **MLB suspended games** keyed to their original date leaked later outcomes into 36 of 27,619 games; the corrected Phase III tables
  exclude all 36 and a regression test detects the leak. The corrected reruns reproduce Phase II within 0.0004.
- NFL 2026 week-14 labels were wrong for 402 rows (excluded; E20 effect $-0.0498$ becomes $-0.0521$ after the fix).
- NFL-E11 results (`roster_ol`, `roster_both`) not reproducible because of a hash-seed tie-break.
- `rapm.Data.sigma2` pools stint variance across all months including test (affects only the Kalman path; primaries unaffected).
- NBA player forecasts carry a report-horizon mismatch (trained on the report one hour before tip, applied about 20 hours before), flagged on every record.
- Raw NBA data: a command deleted `data/raw/nba` once; manifests were later verified file by file and predictions reproduced
  from the current files, but whether current files equal the originals cannot be proven. Protection (immutable flags) was
  added afterwards.

**Baseline and claim defects (the largest class)**

- Baselines that ignored teammate absences made basketball player gains look up to about three times too large (BB-E09: lab
  $-0.0710$, fair baseline $-0.0233$).
- Phase I tennis: a stronger Elo keeps 72% (ATP) and 55% (WTA) of the gain; adding rank, points and age leaves ATP at $-0.0057$, WTA at $-0.0027$.
- NFL-E05: $-0.72$ CRPS over a constant but only $-0.125$ over an Elo-linear model.
- MLB-E03: a Poisson baseline scored no better than a coin flip; "NegBin beats Poisson" was calibration, not skill.
- NFL-E31 compared against a strawman (independence for own-stat pairs that are mechanically dependent).
- MATH-E19 "Kalman beats Elo" was mostly a weak baseline (a home-advantage bias in `elo_linear`).
- MATH-E40's headline $-0.99\%$ was a row-pooling artefact (85% from one 84,000-row file; the sources are also not independent: duplicate predictions and shared games); the experiment-level mean is $-0.14\%$ [$-0.61$, $+0.26$], so the auditor set Inconclusive.
- MATH-E31's memory comparison ("NBA 0.9 seasons versus about 2 elsewhere") ignored the offseason shrink; like for like the figures are NBA 0.07, NFL 0.25, ATP 0.35, WTA 0.42.
- MATH-E26 was marked Rejected by its author using a CI-excludes-minimum rule; the protocol wording for a significant sub-minimum gain is Inconclusive (auditor status).
- BB-E19's gain over the Phase II model ($-0.0129$) is mostly new workload, Kalman and vacancy features; against the auditor's boosted baseline without empirical-Bayes features it is $-0.0020$.
- NFL-E36's key-number reweighting gain ($-0.127$ log score) is real and out of sample (fitted on 2008-2017) but exploratory, not pre-registered, and only shows that a Gaussian cannot represent the score lattice; it is not a model gain.
- Grid edges in baseline tuning (NFL half-lives, 3PA decay, NCAAM hca and neutral-site parameters, WOWY windows) were flagged repeatedly.
- **Phase IV**: the BB-E63 baseline used continuity-corrected quantiles, which are not pinball-optimal for integer outcomes; with a fair baseline the 3PM gain reverses. NFL-E47's Holm value had been computed with date and game clusters only. The NFL information-parity test gave the simulator 2 tuning evaluations against about 1,180 for the baseline. BB-E59 reported "about 97%" of information in own status (94 to 95% is correct) and used removal ablations that understate reliance; its "no report" model leaks listing through candidate-set membership (conservative direction). BB-E65's population is fixed to the one-hour report. Procedural: freeze files written seconds after a test job began (NFL), an unhashed pre-registration and a source file edited after its freeze (NBA player; outputs verified equal), `n_variants_tried` bookkeeping that omits superseded runs.
- Process: n_variants_tried disagreements (tennis 480/481 in JSON versus about 720 in the report; NFL team omitted a 654-evaluation Elo search), a pre-registration file time later than a primary prediction file (MLB-E25), missing `FROZEN.md` hash listings for NFL and MLB specs, `research/hypotheses/phase3_tennis.json` edited after freezing, and Holm families that differ from the registered ones.

## 7. What the audit cannot establish

- Retrospective publication times of injury reports and announced starters.
- That the current raw files equal what was first downloaded (upstream files change; manifests record what was fetched).
- The order of pre-registration relative to test scoring beyond file times.
- Anything about data the lab has not seen: only the ledger can.
- Independence of the auditor from the model family used to build the labs.

## 8. Reproduce an audit

```bash
uv run python -m labs.audit.leakage                 # Phase I leakage tests
uv run python -m labs.audit.family                  # Holm / BH over the primaries
uv run python -m labs.audit.verdicts                # Phase I verdict assembly
uv run python -m labs.audit.phase3.rescore          # Phase III NFL / MLB / tennis rescoring
uv run python -m labs.audit.phase3_bb.rescore       # Phase III basketball
uv run pytest -q                                    # regression tests for every fixed defect
```

Most audit modules need the saved predictions in `artifacts/predictions/` and raw data (see REPRODUCIBILITY.md); the
`research/audits/*.md` reports describe what each one does.
