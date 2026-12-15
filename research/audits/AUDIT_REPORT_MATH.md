# Independent audit of MATH-E01..E24 and commit f596dba, 2026-12-14

Verdicts for the 24 experiments: **2 Replicated (E22, E23), 6 Inconclusive (E01, E10, E14, E15, E18, E19),
16 Rejected, 0 Validated.** Every author status matches the pre-registered decision rule when reapplied. Per-experiment
files: `research/audits/MATH-*.json`. A replicated comparison is not evidence of beating a market; nothing here is
betting advice.

## What was done
- **Rerun.** All five mathematics modules were run in an isolated copy of the repo (`data/raw` linked read-only,
  originals untouched). All 24 prediction files and `results_sim.json` reproduced exactly. Comparison: `labs/audit/phase2/math_rerun.json`. Lab source predictions were not regenerated
  here (the first audit reproduced all 38).
- **Leakage review.** Calibrators, pool weights and tau are fitted on validation rows only. Source validation
  predictions are out of sample with respect to fitting (walk-forward or train-only fits), but hyperparameters and
  model choice used the same validation blocks, and several members are refitted on a longer window for test.
  Ensemble membership follows the stated rule (no oracle, market, ablation or constant columns). The Kalman filter
  passes a future-perturbation test (no earlier prediction moves).
- **Independent reimplementation** (`labs/audit/phase2/`, no mathematics-lab code): ensembles E14/E15, the Kalman
  filter E18/E19 from raw ESPN files with its own tuning, and the Markov chain and uncertainty mixture E22/E23.
  E22/E23 reuse the tennis lab's pre-match serve-point probabilities.
- **Multiplicity** (`math_family.py`): Holm and BH over the 24 MATH primaries and over all 62 primaries (38 + 24),
  day-clustered with a week-clustered sensitivity.

## Positive findings
| Claim | Lab | Independent | Stronger comparator | Verdict |
|---|--:|--:|---|---|
| E22 ATP serve uncertainty vs raw simulator (log loss) | -0.0103 | -0.0113 (own tau 0.035) | vs Platt-recalibrated raw: +0.0003 [-0.0001, +0.0008] | Replicated |
| E23 WTA, same | -0.0113 | -0.0124 | vs Platt: -0.0001 [-0.0004, +0.0002] | Replicated |
| E14 ATP ensemble vs lab logistic | -0.0014 | -0.0014 | vs recalibrated logistic: -0.0007 [-0.0014, +0.0001] | Inconclusive |
| E15 WTA ensemble | -0.0012 | -0.0012 | vs recalibrated logistic: -0.0012 [-0.0021, -0.0003] | Inconclusive |
| E19 NBA Kalman margin CRPS | -0.0394 | -0.0398 | vs Elo + trailing home margin: -0.0092 [-0.0231, +0.0045] | Inconclusive |
| E18 NBA Kalman win log loss | -0.0015 | -0.0015 | vs Elo + trailing home margin: -0.0012 [-0.0027, +0.0003] | Inconclusive |

1. **Tennis serve uncertainty is probability shrinkage for the match winner.** It beats only the uncalibrated
   simulator. One-parameter alternatives do as well. The lab says this in prose; MATH-H05 should be worded to match.
2. **Its total-games distribution is a real and unclaimed improvement.** Log score against an empirical
   surface/best-of lookup table (which beat the plain Markov model in TEN-E05/E06): ATP -0.029 [-0.039, -0.017],
   WTA -0.025 [-0.032, -0.019]; also better than the best global shrinkage of the serve gap (about -0.037). This was
   not the pre-registered primary and was examined after test data were seen. Preregister it and test it on new
   matches before claiming it.
3. **E19 is mostly a weak baseline.** `elo_linear` has a home-advantage bias that a filter with drifting home
   advantage removes. Survives Holm, misses the 0.05-point minimum, and the lab's validated ridge model is better
   than the Kalman.
4. **Ensembles.** Reproduced; too small for the 0.002 threshold and not significant after Holm. Equal-weight
   pooling is clearly worse than the lab primary, so the fitted weights (mostly logistic and gradient boosting) matter.

## Multiplicity
- Only E19, E22 and E23 pass Holm (over 24 and over 62). E14 (p=0.0066 raw) and E15 (p=0.011) do not.
- Growing the family from 38 to 62 removes no Validated verdict. BB-E08 (already Replicated) moves from Holm
  p=0.047 to 0.12, and MLB-E01 (already Inconclusive) from 0.034 to 0.084. No status changes.

## Other observations (MATH)
- E24 is vacuous on test: validation picked tau=0, so primary and baseline are identical.
- E22/E23 metadata calls `lab_markov_recal` validation-recalibrated; the tennis code fits it on all pre-split data.
- MATH-H07 ("simulators under-predict extremes") is partly stale scale. Rescaling sigma by the validation RMS of z
  lowers NBA ridge `|z|>1.96` from 8.4% to 5.5% (nominal 5%); 3-sigma stays about double nominal (0.58% vs 0.27%).
  NBA Kalman excess is unchanged. Restate as scale drift plus a smaller heavy-tail effect (`math_tails.json`).
- Post-test columns (`kalman_linear`, `lab_markov_recal`) are disclosed and set no status. The order of
  preregistration and test scoring cannot be verified from file times or the single early commit.
- `artifacts/export/predictability.json` and MATH-H08 were not audited beyond reading the code.
- Five 2026-12-13 NBA games in E18/E19 come from ESPN scoreboard snapshots; the release files still show them as
  scheduled, and the processed table keeps `status_type_name=STATUS_SCHEDULED` with `completed=True`.

## Commit f596dba (`apex/`)
Checks passed: existing tests; real forecast ledger chain and anchors verify (348 records); 1,643 manifest entries
present and unchanged; 814 pinned `phase1-end` hashes match; every file in `data/raw` carries the immutable flag;
caller cannot backdate or set `seq`; duplicate check now under the lock; truncation before an anchor is detected.

Defects (not edited; strict-xfail tests in `tests/test_audit_defects.py`):

| # | Severity | Defect |
|---|---|---|
| 1 | High | `ledger.verify(ledger.OUTCOMES)` fails on the real ledger now: outcomes are checked against forecast anchors. Outcomes are not anchored at all. |
| 2 | High | `record_outcomes` accepts results for events that have not started, and `daily.py` records whatever a plugin returns (not filtered to the due set). The first record is permanent. |
| 3 | Medium | All ledger guards are `assert`s; `python -O` records forecasts for started events. |
| 4 | Medium | The earlier MAE-versus-CRPS defect is only half fixed: a baseline without sigma and a primary with sigma are still compared across losses. No current experiment is affected. |
| 5 | Medium | `pmf_scores` clips the outcome to each model's own support, so unequal K is not comparable; a negative outcome wraps to the top of the support. |
| 6 | Medium | `fetch` freezes an empty download (every later call then fails on rename) and does not protect adopted cache files. |
| 7 | Medium | `integrity.verify` trusts the last manifest line for a path, so an appended line re-baselines a changed file; pinned versions are never checked. |
| 8 | Low | One unparseable timestamp aborts the whole `record_many` batch (and in `daily.py`, `horizon()` does the same for a lab). |

Not tested, by reading: `anchors.jsonl` is not itself chained and `verify` passes if it is absent; records appended
after the last anchor can be truncated; `fetch` does not re-hash a cached file; quantile coverage uses the nearest
stored level without checking that the required levels exist. Anchors are only protective if committed to git.

## Reproduce
`uv run python -m labs.audit.phase2.{math_ensemble,math_tennis,math_kalman,math_family,math_tails}`;
`math_rerun_compare <isolated copy after running labs.mathematics.*>`; `math_verdicts`; `uv run pytest`.
The auditor's stronger comparators were chosen after the lab results were known and are not preregistered; they
show how much of an effect depends on the baseline, not its exact size.
