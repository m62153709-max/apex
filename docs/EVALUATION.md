# Evaluation methodology

How APEX decides whether a model is better than another, and how it avoids fooling itself. Implementation:
`apex/metrics.py`, `apex/scoring.py`, `apex/prospective*.py`, `apex/freeze.py`; rules: `research/PROTOCOL*.md`.

The central rule: **metrics are never supplied by experiment authors.** An experiment saves per-event predictions; 
`python -m apex.scoring` recomputes every number from them.

## 1. Proper scoring rules

A scoring rule is proper if the forecaster minimises expected loss by reporting their true belief. APEX scores
distributions, not just point forecasts. Lower is better throughout.

| Target | Rule | Definition (code) |
|---|---|---|
| Binary event (win, plays, exceeds a line) | **Log loss** (primary) | $-\frac1n\sum \big[y\log p + (1-y)\log(1-p)\big]$ with $p$ clipped to $[10^{-12}, 1-10^{-12}]$ (`log_loss`, `log_loss_each`) |
| | **Brier score** | $\frac1n\sum (p-y)^2$ (`brier`) |
| | Accuracy (descriptive only, not proper) | ties at $p = 0.5$ count as 0.5 |
| Gaussian continuous | **CRPS** (closed form) | $\text{CRPS}(N(\mu,\sigma^2), y) = \sigma\Big[z\,(2\Phi(z)-1) + 2\varphi(z) - \tfrac1{\sqrt\pi}\Big]$, $z = (y-\mu)/\sigma$ (`crps_gaussian_each`) |
| Point forecast without sigma | MAE | never compared with a CRPS (`scoring.py` refuses the mix) |
| Count (pmf over $0..K-1$) | **Discrete CRPS**, log score, interval coverage | CRPS $= \sum_k \big(F(k) - \mathbb{1}\{k \ge y\}\big)^2$ using the *real* outcome (the support is padded with $F=1$) so a short support is not rewarded on tail events; log score $-\log p_y$ treats the top bin as "$K-1$ or more" (`pmf_scores`) |
| Quantile forecasts | **Level-weighted pinball (quantile CRPS)** | section 2 |

Why log loss is primary for win probabilities: it is proper, it is sensitive to confident errors, and it is the natural
objective for the likelihood-based models. The literature replication LIT-007 (Wheatcroft) was reproduced on this point.
Gains are reported as differences in per-event loss, "primary minus baseline", so a negative number favours the challenger.

## 2. Quantile CRPS and the level-weighting correction

For a forecast with quantiles $q_\tau$ at levels $\tau$, CRPS can be written as twice the integral of pinball loss over
$\tau \in (0,1)$:

$$ \text{CRPS}(F, y) = 2 \int_0^1 \rho_\tau\big(y - q_\tau\big)\, d\tau, \qquad
\rho_\tau(u) = \max(\tau u, (\tau - 1) u). $$

With a finite, possibly *unequally spaced* set of levels, each level must be weighted by the width of the $\tau$-interval it
represents; the interval edges are the midpoints between consecutive levels, with 0 and 1 at the ends:

$$ \widehat{\text{CRPS}} = 2 \sum_{k} w_k\, \rho_{\tau_k}(y - q_k), \qquad
w_k = e_k - e_{k-1},\; e_0 = 0,\; e_K = 1,\; e_k = \tfrac{\tau_{k} + \tau_{k+1}}{2}\ (1 \le k < K). $$

(`quantile_crps_each`). Equal spacing reproduces the plain mean of the pinball losses.

**A defect found and fixed.** Until 2026-12-15 the quantile scorer weighted unequally spaced levels equally. The independent
auditor found this in Phase II; it is fixed and all Phase III audits use the corrected weights. **CRPS values for
quantile targets computed before the fix are not comparable with later ones.**

## 3. Calibration

- **Reliability bins.** Predictions are bucketed into deciles; for each bin the mean forecast, observed frequency and a
  Wilson 95% interval for the frequency are stored (`calibration_bins`).
- **Expected calibration error.** $\text{ECE} = \sum_b \frac{n_b}{n}\,|\bar p_b - \hat f_b|$ (`ece`).
- **Coverage.** For Gaussian and quantile forecasts, the observed share of outcomes inside the central 50, 80 and 90 (95)
  percent intervals is compared with nominal. The minimum number of independent clusters for coverage of an 80% interval
  within $\pm 0.05$ at 95% confidence is about 246.
- **Probability integral transform.** For Gaussians $z = (y - \mu)/\sigma$ with a ten-bin PIT histogram; for quantile
  forecasts the PIT is taken under the piecewise-linear CDF through the stored quantiles (tails map to the tail midpoint).
- Calibration is reported alongside skill because a model can improve log loss and still be miscalibrated in a region
  (for example the NCAAM filter: ECE 0.018 on the out-of-era holdout versus 0.007 for Elo).

## 4. Chronological backtesting

- **Chronological splits only:** train, then validation, then test. Hyperparameters and model choice use validation only.
  Walk-forward (expanding window) refits are used where state evolves; features for an event use only events earlier in time.
  Events on one date are predicted before any of that date's results are used.
- **Rolling-origin validation** on seasons strictly before the test seasons for all Phase III selection.
- **Leakage tests by perturbation.** The auditor and several labs randomise every outcome on or after a cut date, rerun the real
  code, and require that every earlier feature or prediction is unchanged to the last digit (and that the test has power,
  by showing later outputs *do* move). This has caught real defects (section 9 and AUDITING.md).
- **Orientation.** Binary targets use a fixed rule that cannot encode the outcome (alphabetical or ID order, or home team);
  `apex.experiment.save` rejects a constant $y$.
- **Information parity.** The baseline gets the same information as the challenger (injury status, expected minutes,
  quarterback, weather, rest) unless information is the thing tested.

## 5. Uncertainty: clustered bootstrap

`paired_bootstrap(diff, clusters, n_boot=4000)` gives a 95% percentile interval for the mean of per-event loss differences,
resampling **whole clusters** (match days, ISO weeks, games, players, tournaments) so that dependence within a cluster is respected.
For cluster $c$ with sum $S_c$ and size $n_c$, each replicate is $\sum_{c \in B} S_c / \sum_{c \in B} n_c$. The reported
bootstrap p-value is $2\min(\Pr[\text{boot}\le 0], \Pr[\text{boot}\ge 0])$, **floored at $1/n_{\text{boot}}$**, so very small p-values
are floors, not estimates. `apex.scoring` also stores a week-clustered interval. The auditor re-scores with day, ISO-week,
game and (for player rows) player clusters and keeps the **widest**. Player-level experiments cluster by game or player, because
five stats for ten players in one game are about one game cluster.

Known limitation: clustering by date ignores dependence of a team across dates (several intervals widen with week clusters).

## 6. Multiplicity: Holm and Benjamini-Hochberg

- **Holm-Bonferroni** controls the family-wise error rate at 0.05. With $m$ ordered p-values $p_{(1)} \le \dots \le p_{(m)}$,
  adjusted $\tilde p_{(k)} = \max_{j \le k} \min\{1,\,(m - j + 1)\,p_{(j)}\}$ (`holm` in `labs/mathematics/phase3/common3.py`).
- The auditor applies Holm over all primaries of a family (all 38 Phase I primaries; then 62 with mathematics; per workstream
  in Phase III), two-sided, with date-clustered robust p-values and a week-clustered sensitivity; **Benjamini-Hochberg** is also
  recorded, and BH at $q = 0.10$ is allowed for secondary claims only, never for the primary verdict.
- The family size $m$ and the **number of variants tried** (`n_variants_tried`: every configuration whose validation or test score
  was seen) are recorded. The audit checks them against logs where it can (for example the 428 NFL workload tuning evaluations reconcile exactly).
- Growing the family from 38 to 62 primaries changed no status (BB-E08 Holm p moved 0.047 to 0.12).
- Holm removed several apparent Phase I wins (BB-E01, NFL-E02, NFL-E04, INT-E01, INT-E02, TEN-E09).

## 7. Minimum effect sizes and the decision rule

Every experiment pre-registers a **minimum meaningful effect**. A gain below it is **Inconclusive however significant**. For
the Phase III mathematics workstream the author rule is (`decide` in `common3.py`), with mean $\Delta$ and interval $[\ell, u]$:

| Condition | Status |
|---|---|
| $u < 0$ and $-\Delta \ge$ minimum | Preliminary (candidate for audit) |
| $\Delta \ge 0$ or $\ell > -$minimum (interval excludes the minimum) | Rejected |
| otherwise | Inconclusive |

Protocol III words the sub-minimum case as Inconclusive; the auditor noted where an author used the stricter rejection rule
(MATH-E26, whose auditor status is Inconclusive). Statuses authors may set are Preliminary, Inconclusive and Rejected; Replicated and Validated belong to the auditor.

## 8. Pre-registration, frozen specifications and holdouts

1. **Pre-registration.** Before any test metric is computed, `research/reports/<name>_prereg.md` states the splits, the
   baseline, the primary model per experiment, the metric and the minimum effect. Anything changed after seeing test results
   is disclosed in that file and in the experiment's `weaknesses`. Order is checked by the auditor from file timestamps
   (there was no version control while experiments ran, so this rests on file times; see REPRODUCIBILITY.md).
2. **Previously examined seasons.** Every retrospective test season has been seen (NBA 2023-27, NCAAM 2023-27, NFL 2022-26,
   MLB 2024-26, tennis 2024-26). Results on them are labelled "previously examined" and are descriptive. They cannot
   validate a model.
3. **Holdout levels** (`research/PROTOCOL_HOLDOUT.md`): L0 seen seasons (descriptive) < L1 out-of-era holdout (earlier seasons
   never used, for example NCAAM 2008-2010 in BB-E57, ATP and WTA 1996-1999 in TEN-E25 and E26, NFL 2003-2005) < L2 the prospective ledger.
   Only L2 can support the word "validated".
4. **Frozen specification** (`apex/freeze.py`). `FROZEN.md` holds a `spec_id`, `model_version`, supporting experiment IDs, the SHA-256 of
   every code file in the model path, of the configuration and of the training-data manifest lines, and one **spec hash** =
   SHA-256 of the sorted `path:sha256` listing. It also records the training end date, selection seasons, `n_variants_tried`,
   the primary metric, both baselines (best APEX model and strongest simple model), the minimum effect, the sample-size plan
   and the freeze time. Editing a frozen file creates a new spec with a new version and resets all look counters.
5. **Looks.** One look per frozen spec per out-of-era holdout. Prospectively, at most three looks (at the planned $n$, $2n$, $4n$), alpha
   split 0.5/0.3/0.2 over looks; interim looks may stop a model for futility or harm, never declare success early.
6. **No peeking.** Nobody may compute an L1 or L2 metric while developing a spec; any change driven by it voids the freeze.

## 9. Fair baselines (the Phase II lesson)

The strongest single methodological finding is about baselines, not models. A challenger is only informative against a baseline
tuned as hard, on the same validation data, with the same information. In Phase II, baselines that ignored teammate
absences made basketball player gains look up to about three times larger than against a fair comparator (BB-E09: $-0.0710$
claimed, $-0.0233$ against the logistic with absences; $-0.0667$ is the auditor's independent boosted model with absences over the lab's no-absence baseline; BB-E10 $-0.065$ versus $-0.028$, BB-E15 $-0.174$ versus $-0.101$).
Grid edges are treated as defects; the auditor extends searches (for example 400 more Elo evaluations in tennis, a boosted
no-hierarchy participation baseline in basketball, which cut the BB-E19 gain from $-0.0129$ to $-0.0020$) and reports results against the *stronger* comparator.

## 10. Sample size and power

Power calculations use the paired normal approximation $n = \big((z_{1-\alpha/2} + z_{0.8})\,\text{sd}_{\text{diff}} / \delta\big)^2$ with
$\text{sd}_{\text{diff}}$ measured from the saved retrospective predictions. For win probabilities the numbers are large
(thousands of games per comparison; see PROSPECTIVE.md), so most small gains cannot be confirmed within a season. Retrospective
precision is high, for example MLB plate-appearance effects of 0.0002 to 0.0025 are estimated precisely (548,000 PAs) but are
practically negligible. Statistical significance and practical significance are kept separate.

## 11. What "better" means in the reports

Reports and the leaderboard state: the loss and its units, the baseline, the difference with a clustered interval, the sample
size ("$n$ = X games (Y records)"), whether the interval includes zero, the pre-registered minimum, the Holm-adjusted $p$ and
family size, and the audit status. Phrases such as "validated" or "edge" are not used for retrospective results.
