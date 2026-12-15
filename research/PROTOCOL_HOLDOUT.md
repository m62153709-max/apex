# Freeze-and-prospective protocol (Phase III; binding with PROTOCOL.md, PROTOCOL_PHASE2.md, PROTOCOL_PHASE3.md)

Goal: a model can only earn evidence on data it could not have influenced. All retrospective test seasons (NBA 2023-27, NCAAM 2023-27,
NFL 2022-26, MLB 2024-26, tennis 2024-26) are burned. Holdout levels, weakest to strongest:
L0 seen seasons (descriptive only) < L1 out-of-era holdout (pre-window seasons, `research/reports/holdout_inventory.md`) < L2 prospective ledger.
Only L2 can support the word "validated" (and only the independent auditor decides).

## 1. Freezing a model spec
A spec is frozen by writing `labs/<lab>/phase3/<workstream>/FROZEN.md` containing:
1. `spec_id`, `model_version` (must differ from every earlier version and change whenever anything below changes), `experiment_id`s supporting it.
2. SHA-256 of every code file in the model path (sorted, concatenated as `path:sha256`), of the config/hyperparameter JSON, and of the training-data manifest lines
   (`data/manifests/<sport>.jsonl` entries used); then one **spec hash** = SHA-256 of that listing. Compute with `apex.freeze.freeze(...)`
   (`uv run python -m apex.freeze <FROZEN.md dir> files...`), which writes the listing and the hash. Git is not required.
3. Training window end date, hyperparameter-selection data (seasons used), `n_variants_tried` (every configuration whose validation or test score was seen),
   the primary metric, the baseline(s) (best existing APEX model AND strongest simple model, frozen too), the pre-registered minimum effect and the sample-size plan (section 4).
4. Date and time of freezing in UTC. A spec edited after freezing is a new spec with a new version and **resets all look counters**.
The freeze file is the pre-registration for that model's L1 and L2 evaluation; `research/reports/<workstream>_phase3_prereg.md` must reference its hash.

## 2. When a first clean evaluation is allowed
- L1 (out-of-era holdout): once the spec is frozen; one run only (the "look"). Data are used backward-in-time, so refit sequentially inside the window and only use parameters from before.
- L2 (prospective): only after (a) freeze, (b) independent auditor review of the retrospective evidence, (c) director approval, (d) the plugin proposal is merged under a new `model_version`.
  Forecasts are recorded by the daily cycle only for events that have not started; there is no retroactive entry.
- Nobody may compute any L1/L2 metric during development of a spec ("peeking"); `apex.prospective` output for a model under development is reported but may not drive changes. Any change driven by it voids the freeze.

## 3. Number of looks and multiplicity
- L1: exactly one look per frozen spec per holdout. A second look requires a new frozen spec and counts toward the family.
- L2: looks are scheduled, not continuous. Pre-specified analysis points are the earliest sample size at which the planned power is reached (section 4), then every doubling of independent events. A model gets at most **3 looks** (primary at the planned n, then n x 2 and n x 4). Spending: Bonferroni-Holm over looks with alpha split 0.5/0.3/0.2 (alpha_total 0.05 per family), or an alpha-spending boundary if the director prefers; interim looks may only stop a model for futility or harm (never declare success before the planned n).
- Family: all Phase III primaries (one per spec) form one family, tested with Holm (strong FWER 0.05) separately for each (sport, metric) pair if the workstream pre-registers fewer than 10 primaries; otherwise Benjamini-Hochberg at q = 0.10 is allowed for secondary claims, never for the primary verdict. Report adjusted and unadjusted p-values and the family size m; `n_variants_tried` enters m for any selected spec.
- Intervals: cluster bootstrap by game and by date (`apex.prospective`); the verdict uses the more conservative (wider) of the two.
- The minimum effect is pre-registered; a gain below it is Inconclusive however significant. Only the auditor sets Validated.

## 4. Starting prospective evaluation: events and minimum samples
Counted in **independent events** (distinct games, or distinct game-dates when forecasts share a slate), not records: a player prop forecast of 5 stats x 10 players in one game is ~1 game cluster.
Paired test of challenger versus baseline on the per-event loss difference, normal approximation, one cluster per game:
n = ((z_(1-alpha/2) + z_(0.8)) * sd_diff / delta)^2, with sd_diff measured from the existing retrospective predictions (`artifacts/predictions/*.parquet`):

| Sport / task | sd of per-game log-loss difference | delta (min effect) | n games, alpha 0.05 | n games, alpha 0.005 (Holm over ~10) | at one season's volume |
|---|--:|--:|--:|--:|---|
| NBA win, injury-aware vs base (BB-E17) | 0.087 | 0.003 | 6,601 | 11,196 | 5.4 / 9.1 seasons |
| NBA win, roster-aware vs base | 0.162 | 0.003 | 22,888 | 38,819 | 19 / 32 seasons |
| NFL win, elo variants (NFL-E01) | 0.155 | 0.005 | 7,495 | 12,711 | 28 / 47 seasons |
| MLB win, logit vs elo (MLB-E01) | 0.077 | 0.002 | 11,665 | 19,784 | 4.8 / 8.1 seasons |
| MLB win vs elo with starter | 0.0385 | 0.001 | 11,635 | 19,733 | same |
| Tennis winner, logit vs Elo (TEN-E01) | 0.230 | 0.005 | 16,609 | 28,169 | about 10 / 17 tour seasons |
Consequence: **win-probability gains of the size seen retrospectively (0.002-0.01) cannot be confirmed prospectively within a season for any sport.** Prospective evidence is useful
for (i) calibration and gross failure detection (a model is worse than baseline by >= 0.02 can be flagged at about n = 200-400 events),
(ii) larger-effect targets (player minutes, participation, quantile targets), where sd_diff/delta is much smaller, and (iii) pooling forecasts over many seasons.
For coverage of an 80% interval within +/- 0.05 (95% confidence): >= 246 independent clusters (more with several stats per cluster; use the design effect reported as n_records / n_games).
For each new target the workstream computes its own sd_diff from the retrospective predictions and writes the same table in its prereg.

Start rules by sport (events the ledger records for events that have not started; one forecast per event_id per model_version per horizon):
- NBA/NCAAM: from the first game after approval; primary horizon T-6h (injury report known), the T-24h forecast is secondary.
- NFL: regular-season games from the next week; one record per game; players clustered by game.
- MLB: starts at opening day 2027 (off-season now).
- Tennis: tour-level main-draw matches only (out-of-scope events are excluded from verdicts; see `research/PROSPECTIVE_NOTES.md`).
- The minimum number of independent events before **any** per-model performance claim: 100 games for descriptive calibration, the table above for comparative claims.
- A model_version is never compared with another on different events: comparisons are paired on shared event_id and horizon.

## 5. Reporting
`python -m apex.prospective` (artifacts/export/prospective_models.json, research/PROSPECTIVE_MODELS.md) lists per model_version and target: n_records, n_games,
n_dates, metric, cluster-bootstrap CI, calibration; verdict language in all reports: "n = X games (Y records)". `python ops/health.py` reports scheduler health.
