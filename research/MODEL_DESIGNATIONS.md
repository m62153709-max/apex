# Model designations: PRODUCTION, BENCHMARK, CHALLENGERS (2026-12-15)

Written by the independent auditor at the director's request (Section 2 of the directive). Inputs read: `research/audits/*.md` and
`*.json` (Phase I, II, III incl. AUDIT_PHASE3_BASKETBALL, AUDIT_PHASE3_NFL_MLB_TENNIS, AUDIT_PHASE3_MATH), `research/LEADERBOARD.md`,
`research/PROTOCOL.md`, `research/PROTOCOL_HOLDOUT.md`, `artifacts/export/prospective_models.json`, the prospective plugins
(`labs/*/prospective.py`), the shadow modules and FROZEN files, and the ledger (read only). Machine-readable twin:
`artifacts/export/model_designations.json`. Nothing was computed except ledger counts and a few arithmetic scalings that are marked "(my arithmetic)".
No ledger write, no `apex.daily`, no edits to research code, no data or ledger files touched.

## 0. Ground rules applied

1. **No model is prospectively validated.** All retrospective test seasons are seen (L0). Only L2 (the ledger) can support the word "validated",
   and only the auditor decides. The prospective ledger holds a handful of games per model (section 3).
2. **Nothing replaces production.** A designation is a role, not a promotion. Where audit evidence supports no better model than the one already
   forecasting, that model stays PRODUCTION. Shadow modules stay challengers.
3. **PRODUCTION = what the ledger plugins forecast today (a research forecast, not betting advice).** It is production in the operational
   sense only; it is not "validated". Audit statuses below are copied exactly from `research/audits/<ID>.json`.
4. **BENCHMARK = the model a challenger must beat on the same events**, chosen as the strongest simple, audited comparator that carries the same
   information. Where the production model is itself the strongest simple model, the benchmark is the next simpler model.
5. **CHALLENGER = a frozen (or freezable) alternative with some audit support.** Labelled SHADOW (recording in the ledger, never user-facing)
   or RESEARCH (experiment only, no plugin, no ledger records).
6. **PRODUCTION forecasts and RESEARCH experiments are separated** in section 4 versus section 6. A research experiment never appears in a user-facing
   forecast; a component of a production forecast whose audit status is Inconclusive or Rejected is called out as such.

## 1. Summary table

| Task | PRODUCTION (model_version, experiments, audit) | BENCHMARK | CHALLENGERS | Verdict |
|---|---|---|---|---|
| NBA player participation | nba-v2.1 `p_play`; BB-E09 Replicated | absence-aware logistic (BB-E09/E19 baseline) | **nba-v3.0-pplay-shadow** (BB-E19 Replicated), SHADOW, 0 ledger records so far | production unchanged; the only challenger whose gain is detectable within about one season |
| NBA player performance distributions | nba-v2.1 player stats; BB-E10 Inconclusive, E11 Replicated, E12 Inconclusive, E13 Replicated, E14 Replicated, E15 Replicated, E16 Inconclusive | tuned EW-rate baselines with teammate absences (the fair baselines used by the audits) | BB-E29 Gamma-Poisson/Beta-Binomial points (Inconclusive), RESEARCH only | production unchanged; no stat challenger clears its minimum |
| NBA game outcomes | nba-v2.1 game; BB-E17 Replicated (win), BB-E18 Replicated (margin), BB-E03 Validated (total) | nba-v2.0 injury-aware logit (BB-E08 Replicated); floor BB-E01 logit | none designated | production unchanged; v2.1 vs v2.0 not confirmable prospectively |
| NCAA basketball game outcomes | ncaam-v2.0; BB-E06 Validated (win), BB-E07 Validated (margin) | tuned Elo (BB-E49 Inconclusive) | **ncaam-v3.0-kf** (BB-E50 Inconclusive, BB-E57 Replicated), SHADOW, 0 ledger records so far | production unchanged; gain not detectable prospectively |
| NFL player performance | nfl-v2.0 player; NFL-E12 Replicated, E13 Inconclusive, E14 Replicated (published); E15/E16/E18/E19/E20 Replicated (components) | retuned tuned-quantile baseline (NFL-E22 Inconclusive) | additive quantile regression MATH-E34/E35/E36 (Replicated as non-inferior only), RESEARCH | production unchanged |
| NFL game outcomes and scoring distributions | nfl-v2.0 game; NFL-E02 Replicated (win), NFL-E05 Validated (margin), NFL-E06 Validated (total) | QB-aware Elo (NFL-E04 Replicated; NFL-E10 Rejected) and Elo-linear margin | NFL-E36 key-number reweight (exploratory, primary Rejected), RESEARCH | production unchanged |
| Tennis (winner, totals) | tennis-v2.0 in ledger (code now tennis-v2.1); winner = logit_strong (ancestors TEN-E01 Validated, TEN-E02 Replicated; TEN-E11/E12 Rejected as challengers); totals ss_anchored (TEN-E13/E14 Inconclusive) | converged tuned Elo; Elo + rank + points + age | **tennis-v3.0-dyn** stand-alone dynamic filter (TEN-E19 Inconclusive, E25 Replicated), frozen spec, no plugin | production unchanged; challenger beats Elo, not production |
| MLB | **none live** (off-season, no plugin, no ledger records) | tuned Elo / log5 (win); NegBin team runs | reference set for 2027: MLB-E24, MLB-E02, MLB-E20; challenger MLB-E25 (Inconclusive) | nothing to promote; freeze before opening day |

## 2. What "Validated" means for the 11 Phase I experiments

Eleven Phase I experiments carry the label Validated in `research/audits/<ID>.json`: **BB-E02, BB-E03, BB-E06, BB-E07, NFL-E01, NFL-E05, NFL-E06,
NFL-E07, MLB-E02, MLB-E03, TEN-E01.** (The task text lists BB-E02, E03, E06, E07 for basketball; the audit files agree.)

Meaning, per the Phase I auditor's criteria (`research/audits/AUDIT_REPORT.md`, 2026-12-13):
- **Retrospective, seen seasons.** The pre-registered comparison was rerun in an isolated copy (predictions identical, max absolute difference 0),
  rescored independently, passed Holm over all 38 Phase I primaries on date-clustered p-values, was better than baseline in every test
  season (5/5 or 3/3), met the pre-registered minimum effect, and no leakage was found by future-perturbation tests. The test seasons
  (NBA/NCAAM 2023-27, NFL 2022-26, MLB 2024-26, tennis 2024-26) had been examined by APEX before and later became "burned" (PROTOCOL_HOLDOUT).
- **A statement about the pre-registered comparison only, not about the best available model.** Several are against trivial or weak baselines:
  NFL-E01 against a home-rate baseline; NFL-E05 "ratings beat a constant margin" (only -0.125 [-0.187,-0.064] CRPS over an Elo-linear model, below the 0.20
  threshold); NFL-E06 includes observed (not forecast) wind, about 20% of the gain; NFL-E07 beats a smooth discretised Gaussian, so the gain reflects
  known score discreteness; MLB-E02 is a distribution-shape result (NegBin over a mis-dispersed Poisson), not better game prediction; MLB-E03 is NegBin
  versus Poisson calibration, not skill over the base rate; TEN-E01 "beats Elo": quote -0.018 or smaller against a stronger Elo (and -0.0057 [-0.0079,-0.0034] against
  Elo plus rank, points and age), not the headline -0.024; BB-E03 baseline is rolling-10 team scoring.
- **Not prospective.** Later audit phases (II and III) declined to issue Validated for any seen-season result; the Phase I labels pre-date that rule
  and stand as issued. Read them as "retrospectively validated on seen seasons against the stated baseline". I have not changed any audit file.
- **No model is prospectively validated.** The ledger has 198 outcomes in total (section 3), and none of the designated models has more than a handful of
  scored games on one or two dates. No claim of validated skill, accuracy or edge may be made for any model on this list.

## 3. Prospective ledger snapshot (counts only, read 2026-12-15)

Ledger: 1,178 forecast records and 198 outcome records (the numbers in `LAB_STATE.md` were 854 and 181 at an earlier count; the ledger keeps growing).
"Records" are forecast rows, "games" are distinct game events (player records are clustered into their game), "dates" are distinct event-start dates.
Scored = records with an outcome in `outcomes.jsonl`. Counts by horizon label are in the JSON twin.

| model_version | kind | records | distinct games | dates | scored records | scored games | scored dates | horizon labels |
|---|---|--:|--:|--:|--:|--:|--:|---|
| nba-v2.1 | game | 20 | 18 | 3 | 0 | 0 | 0 | T-7d 16, T-24h 2, T-6h 2 |
| nba-v2.1 | player | 337 | 15 | 2 | 0 | 0 | 0 | T-7d 259, T-24h 53, T-6h 25 |
| nba-v2.0 (stopped recording 2026-12-15T03:12Z) | game | 30 | 29 | 4 | 11 | 11 | 1 | T-7d 18, T-24h 1, T-6h 11 |
| nba-v2.0 | player | 243 | 13 | 2 | 175 | 11 | 1 | T-7d 41, T-24h 27, T-6h 175 |
| basketball-nba-logit+ridge-v1 (legacy Phase I, BB-E01) | game | 13 | 13 | 2 | 11 | 11 | 1 | none |
| ncaam-v2.0 | game | 156 | 88 | 3 | 10 | 10 | 1 | T-7d 76, T-24h 35, T-6h 45 |
| basketball-ncaam-logit+ridge-v1 (legacy Phase I, BB-E06) | game | 46 | 46 | 3 | 11 | 11 | 2 | none |
| nfl-v2.0 | game | 16 | 16 | 5 | 0 | 0 | 0 | T-7d |
| nfl-v2.0 | player | 299 | 16 | 5 | 0 | 0 | 0 | T-7d |
| nfl-gamemodel-v1.0 (legacy Phase I, NFL-E03 gradient boosting, Rejected) | game | 17 | 17 | 6 | 1 | 1 | 1 | none |
| tennis-v2.0 | game | 1 | 1 | 1 | 0 | 0 | 0 | T-24h |
| **nba-v3.0-pplay-shadow** | player | **0** | 0 | 0 | 0 | 0 | 0 | not yet recorded |
| **ncaam-v3.0-kf** | game | **0** | 0 | 0 | 0 | 0 | 0 | not yet recorded |
| MLB (any) | | 0 | 0 | 0 | 0 | 0 | 0 | no plugin, off-season |

Notes: nba-v2.1 and nba-v2.0 share 18 game events, but v2.0 stopped recording, so that pairing cannot grow; the in-record `alternative_p_home` fields
(NBA: BB-E01 logit and BB-E08 injury logit; NFL: elo, elo_qb, gbm; tennis: logit_strong, ss_point, strong_elo) are the only continuing in-ledger benchmarks.
The single tennis record is a WTA 125 match, out of scope (`research/PROSPECTIVE_NOTES.md`); `labs/tennis/prospective.py` now says `VERSION = "tennis-v2.1"`
but the ledger has no v2.1 record. A game-record horizon label such as T-6h is a schedule label; the true hours-to-tip is not in the label.

---

# 4. PRODUCTION forecasts (operational, not validated)

Common limitation of every production model: seen-season evidence only; injury reports and announced starters are retrospective archives (publication times cannot
be proven); no model is frozen with a single `apex.freeze` spec hash (see each card); the plugins read audit status from `research/audits/<ID>.json` at forecast time (Phase II
audit defect 1, reported; I did not re-verify every plugin's fix).

## 4.1 NBA player participation: `nba-v2.1` p_play (BB-E09)
- model_version: `nba-v2.1` (player records; code `labs/basketball/phase2/forecast_players_v21.py`, plugin `labs/basketball/prospective.py`). Previously `nba-v2.0` (same p_play experiment).
- Experiments: BB-E09 (participation), BB-E19 is the challenger. Audit status: **BB-E09 Replicated**.
- Historical evidence: BB-E09 log loss 0.2886 (baseline) to 0.2176, -0.0710 [-0.0771,-0.0655] on 104,072 test player-games; against a logistic that includes teammate absences only -0.0233 (Phase II audit). Not Validated: no fresh holdout.
- Prospective: nba-v2.1 player records 337, 15 games, 2 dates, **0 scored**. The v2.0 predecessor: 243 records, 13 games, 2 dates, scored 175 records over 11 games on 1 date (all T-6h).
- Frozen spec: **not frozen.** Missing: an `apex.freeze` listing of the Phase II frame code, config and data manifest; `n_variants_tried`; a FROZEN.md.
- Limitations: trained and tested on the injury report 1 hour before tip but applied at T-7d to T-6h (report submitted for 97-99% of players at 1 h, 74-78% at 24 h; Phase II audit);
  the research injury snapshot was not pinned per experiment; player records carry experiment_id BB-E10 only although they use BB-E09..E16.
- Promotion/demotion: no promotion needed. Demote or flag if a paired comparison against the in-record absence-aware baseline shows log loss worse by 0.02 at n >= 200 games, or calibration ECE above 0.05 at n >= 150 games (section 7 thresholds).

## 4.2 NBA player performance distributions: `nba-v2.1` player stats (BB-E10..E16)
- model_version `nba-v2.1`; components and audit statuses (exactly): points **BB-E10 Inconclusive** (lab -0.0653, auditor's fair baseline -0.028 vs minimum 0.03); rebounds **BB-E11 Replicated** (-0.0214; fair -0.0116);
  assists **BB-E12 Inconclusive** (-0.0146; fair -0.0077, minimum 0.008); threes made **BB-E13 Replicated** (-0.0060; fair -0.0033); three attempts **BB-E14 Replicated** (-0.0229; fair -0.0116);
  minutes **BB-E15 Replicated** (-0.1736 properly weighted lab [-0.1933,-0.1568]; fair -0.101, minimum 0.10, narrow); points+rebounds+assists **BB-E16 Inconclusive** (-0.0112, below minimum).
- Honest label: points, assists and PRA are published from Inconclusive experiments and must say so (Phase II audit). All are unconditional on playing, built from p_play (4.1) and a minutes model.
- Prospective: same as 4.1 (nba-v2.1 337 player records, 15 games, 2 dates, 0 scored; nba-v2.0 scored 175 records, 11 games, 1 date).
- Frozen spec: **not frozen** for the Phase II models. Missing: apex.freeze listing, config, manifest hashes.
- Limitations: same horizon mismatch as 4.1; opponent-allowance features include concurrent games (immaterial per audit); unconditional distributions have zero-mass at DNP so low quantile levels are distorted for every model.
- Promotion/demotion: unchanged; coverage (80% interval) must stay within +/-0.05 of nominal; the prospective bar is >= 246 independent games for that coverage test (PROTOCOL_HOLDOUT section 4).

## 4.3 NBA game outcomes: `nba-v2.1` game (BB-E17, BB-E18, BB-E03)
- model_version `nba-v2.1`, experiment_id on records BB-E17. Audit: **BB-E17 Replicated** (win), **BB-E18 Replicated** (margin), **BB-E03 Validated** (total; retrospective, seen seasons, baseline rolling-10; section 2).
- Historical evidence (3,013 test games): BB-E17 log loss 0.6054 to 0.5937, -0.0117 [-0.0173,-0.0063] over the injury-adjusted baseline without an injury term; the auditor's own model gives -0.0064 [-0.0100,-0.0027]
  over context plus injury adjustment (injury adjustment adds nothing on top of roster strength). BB-E18 margin CRPS -0.1573 [-0.2140,-0.1014] lab, about -0.113 in the auditor's own model.
- Prospective: 20 records, 18 games, 3 dates, **0 scored** (2 at T-6h).
- Frozen spec: **not frozen.** Missing: freeze listing for the Phase II forecasting code and the injury-snapshot pinning.
- Limitations: injury report evidence is retrospective; backtested with the report 1 h before tip and applied about 18 h ahead (recorded in each record); roster-aware model needs about 22,888 games to confirm its edge over base prospectively (PROTOCOL_HOLDOUT section 4), so
  the choice of v2.1 over v2.0 rests on the audit alone.
- Promotion/demotion: keep v2.1. Demote to the benchmark v2.0 only if the audit evidence is overturned or a paired comparison at the same horizon shows v2.1 worse by >= 0.02 log loss at >= 200-400 games.

## 4.4 NCAA basketball game outcomes: `ncaam-v2.0` (BB-E06, BB-E07)
- model_version `ncaam-v2.0` (Phase I `logit_full`/`ridge_full`). Audit: **BB-E06 Validated** (win, retrospective), **BB-E07 Validated** (margin).
- Historical evidence (24,535 test games): BB-E06 log loss 0.5363 to 0.5292, -0.0072 [-0.0087,-0.0056] vs the pre-registered baseline (Elo family); BB-E07 CRPS -0.1116 [-0.1287,-0.0949]. The Phase III auditor judged
  Phase I `logit_full` a stronger model than tuned Elo and "the real decision baseline" for any challenger.
- Prospective: 156 records, 88 games, 3 dates, scored 10 games on 1 date (T-6h). Legacy `basketball-ncaam-logit+ridge-v1`: 46 records, 46 games, 3 dates, scored 11 games over 2 dates.
- Frozen spec: **not frozen.** Missing: freeze listing (Phase I code, features, manifest).
- Limitations: no injury or lineup information; sparse roster information early in the season; Phase I baselines were tuned on seen seasons.
- Promotion/demotion: unchanged.

## 4.5 NFL player performance: `nfl-v2.0` player (NFL-E12, E13, E14; components E15, E16, E18, E19, E20)
- model_version `nfl-v2.0`; experiment ids on the 299 ledger player records: NFL-E12 (32), NFL-E13 (73), NFL-E14 (194). Audit: **NFL-E12 Replicated** (QB passing yards CRPS -1.1820 [-1.5468,-0.8234]; vs auditor's own-history challenger -0.600 [-0.82,-0.35]),
  **NFL-E13 Inconclusive** (rushing yards, below minimum, published), **NFL-E14 Replicated** (receiving yards -0.1716 [-0.2041,-0.1377]; vs challenger -0.097). Components: E15, E16, E18, E19, E20 Replicated; E17 Inconclusive.
- Conditional on playing (E12 and E18 also on the listed starter); unconditional forecasts use NFL-E20 p(play).
- Prospective: 299 records, 16 games, 5 dates, **0 scored**; horizon T-7d only.
- Frozen spec: **not frozen** (no FROZEN.md for NFL Phase II). Missing: apex.freeze listing and manifests.
- Limitations: the schedule starting-QB field looks carried forward (32 of 32 teams list the previous starter; historic change rate 11.3%), so QB-dependent forecasts are carry-forward, not confirmed starters; baseline half-lives sit on the lowest grid edge for six of eight targets; one game's
  stat lines (PIT@JAX) were missing from snaps; clip counts at 0 (Phase II audit item 4, status not re-verified).
- Promotion/demotion: unchanged; rushing (E13, Inconclusive) should stay labelled.

## 4.6 NFL game outcomes and scoring distributions: `nfl-v2.0` game (NFL-E02, E05, E06)
- model_version `nfl-v2.0`, experiment_id NFL-E02. Audit: **NFL-E02 Replicated** (win; log loss -0.0117 [-0.0207,-0.0022], Holm 0.11, fails Holm; uses listed actual QB and observed weather), **NFL-E05 Validated** (margin; versus a constant -0.7207 [-0.8806,-0.5563]; only -0.125 over Elo-linear),
  **NFL-E06 Validated** (total; -0.2802 [-0.3719,-0.1880]; about 20% from observed weather). Both Validated labels are retrospective, vs weak baselines (section 2).
- Prospective: 16 records, 16 games, 5 dates, **0 scored** (T-7d). Legacy nfl-gamemodel-v1.0: 17 records, 17 games, 6 dates, 1 scored game (gradient boosting, NFL-E03 audited Rejected vs logistic).
- Exact-margin probabilities: nfl-v2.0 publishes a Gaussian margin and total only. NFL-E07 (key numbers, Validated retrospectively) was a Phase I product in nfl-gamemodel-v1.0. See challenger 6.5.
- Frozen spec: **not frozen.** Missing: apex.freeze listing and manifests.
- Limitations: p_home and margin_mean come from different models and may disagree (flagged in the record); the closing market was better than these models; NFL win gains are about 28 to 47 seasons from prospective confirmation (PROTOCOL_HOLDOUT table).
- Promotion/demotion: unchanged.

## 4.7 Tennis: `tennis-v2.0` in the ledger, code `tennis-v2.1` (winner TEN-E11/E12 baseline, totals TEN-E13/E14)
- Winner: `logit_strong` (tuned logistic on rank, points, age and margin Elo). Ancestors: **TEN-E01 Validated** (ATP, retrospective; -0.0244 [-0.0307,-0.0183] vs Elo, -0.0175 vs a stronger Elo, -0.0057 [-0.0079,-0.0034] over Elo+rank+points+age), **TEN-E02 Replicated** (WTA; -0.0187 [-0.0234,-0.0141];
  about 55% survives a stronger Elo; a fair simple baseline nearly closes the gap). The challenger `logit_ss` was **TEN-E11 Rejected, TEN-E12 Rejected**. The baseline logit_strong itself has no separate audit record.
- Totals: point-level `ss_anchored`, **TEN-E13 Inconclusive** (-0.0622 [-0.0784,-0.0468], but only -0.0176 [-0.0281,-0.0077] against a baseline given the same win probability; minimum 0.03), **TEN-E14 Inconclusive**.
  The deciding-set component is **TEN-E15/E16 Rejected** and is not published by the v2.1 code; the single v2.0 ledger record did carry `p_deciding_set`.
- Prospective: 1 record, 1 game, 1 date, 0 scored, out of scope (WTA 125). In-scope tennis prospective sample: 0.
- Frozen spec: **not frozen** (phase2_config.json exists but no apex.freeze hash). Missing: spec hash, `n_variants_tried`, and an audit of the plugin outputs live (tennis game scoring was added to `apex.reconcile` per a Phase II requirement; not re-verified here).
- Limitations: main-tour only (WTA 125/Challenger out of scope); data are non-commercial research terms (TennisMyLife), which restrict derived product use; total games assume no retirement; no injury information.
- Promotion/demotion: unchanged.

## 4.8 MLB: no production model
- No MLB plugin, no ledger record, off-season (opening day 2027). Nothing is PRODUCTION. Reference set to freeze before opening day (retrospective evidence only, all seen seasons 2024-26):
  - Team runs distribution: NegBin, **MLB-E02 Validated** (calibration/dispersion over Poisson, retrospective, distribution shape not game skill); with announced opposing starter **MLB-E24 Replicated** (-0.00568 [-0.00796,-0.00338], all three seasons; same as Phase II MLB-E17 Replicated, -0.0057 [-0.0080,-0.0035]).
  - Home win probability: **MLB-E01 Inconclusive** (-0.0026 [-0.0042,-0.0009], survives Holm 0.034 in the lab, starter effect -0.0011 to -0.0016 with CI including 0 in the audit), **MLB-E22 Inconclusive** (-0.0021). No win-probability model has secure evidence over tuned Elo/log5.
  - Pitcher strikeouts (post-lineup/started): **MLB-E20 Replicated** (-0.02499 [-0.0311,-0.0189], mostly workload and lineup; PA model itself -0.0024 not significant).
  - Plate-appearance outcomes: **MLB-E21 Replicated** (-0.0007 CRPS, practically negligible).
- Frozen: none (no FROZEN.md hash listing for NFL or MLB). Missing: everything.

---

# 5. BENCHMARKS (the comparator a challenger must beat on the same event_id)

| Task | Benchmark | Why | In-ledger source for paired scoring |
|---|---|---|---|
| NBA participation | absence-aware logistic (`logit_absence`; log loss 0.2819) and the deployed Phase II xgb p_play (0.2176 in BB-E19 context) | the Phase II xgb is the decision comparison; the logistic is the weaker floor (Phase III audit D2) | `factors.p_play_phase2` on every shadow record; nba-v2.1 p_play on the same event_id |
| NBA player stats | tuned EW-rate baselines with context factor and teammate absences | Phase II baselines that ignored absences exaggerated gains 2-3x | none recorded; research-only comparisons |
| NBA game | `nba-v2.0` injury-aware logit (BB-E08 Replicated: -0.0035 [-0.0058,-0.0011], Holm 0.047 borderline), floor BB-E01 logit | strongest audited simpler model with the same inputs | `factors.alternative_p_home` (logit_injury_BB-E08, logit_full_no_injury_BB-E01) in nba-v2.1 records |
| NCAAM game | tuned Elo `elo_tuned` (BB-E49 Inconclusive vs Phase I Elo, -0.0007); Phase I logit = production | the filter's headline gain is against tuned Elo; the real decision baseline is the Phase I logit (= production) | ncaam-v2.0 record on the same event_id and horizon |
| NFL player | retuned strong baseline NFL-E22 (Inconclusive, 0.7% better than Phase II baseline; wide-grid) | the Phase II baselines were under-tuned | not recorded in-ledger |
| NFL game | QB-aware Elo (Phase I; NFL-E04 Replicated -0.0073 [-0.0125,-0.0020], -0.0030 ns with previous-game starter; NFL-E10 tuned version Rejected) and Elo-linear margin | the audit says ratings beat a constant, but only -0.125 over Elo-linear | `factors.alternative_p_home` (elo, elo_qb, gbm) in nfl-v2.0 records |
| Tennis winner | tuned converged Elo (200+200 extra evaluations did not improve it) and Elo + rank + points + age | retrospective gains over these are 0.003-0.006 | `factors.alternative_p_home` (logit_strong, strong_elo, ss_point) |
| Tennis totals | Elo-conditional lookup given the same win probability and serve level | the pre-registered baseline lacked the primary's inputs | not recorded |
| MLB | tuned Elo / log5 (re-calibrated log5 gains only 0.00009), multinomial PA model | converged | none |

---

# 6. CHALLENGERS

## 6.1 `nba-v3.0-pplay-shadow` (BB-E19), SHADOW, participation only
- Experiments: BB-E19. Audit: **BB-E19 Replicated** (audit note: replicated as a feature-engineering gain; EB hierarchy about 0.002, below the 0.005 minimum). Shadow approval: AUDIT_PHASE3_BASKETBALL, "APPROVED for shadow recording" 2026-12-15.
- Historical evidence (104,072 test player-games): log loss 0.2047 vs Phase II xgb 0.2176, -0.0129 [-0.0142,-0.0115]; vs `logit_absence` -0.0772 [-0.0836,-0.0714]; vs the auditor's boosted baseline without EB features -0.0020 [-0.0024,-0.0015];
  ECE 0.0047 vs 0.0069 vs 0.0224. Pre-registered minimum 0.005 met against Phase II xgb. Seen seasons only.
- Prospective status: **0 records** (the module is wired in `labs/basketball/prospective.py` but nothing has been recorded under this model_version yet).
- Frozen spec: `labs/basketball/phase3/minutes/FROZEN.md` and `FROZEN.sha256` (per-file sha256 of play_oof.py, play_val.py, play_val2.py, play.py, shadow.py, shadow_dryrun.py, min_val.py, frozen_cfg.json, tests/test_bb_minutes_shadow.py; re-frozen 2026-12-15 after audit defect D2). Exact config n=900, depth 7, lr 0.02, min_child_weight 50, subsample 0.8, colsample 0.8, lambda 5.
  The original freeze lists final_run, play, minutes, mrun, data, features and frozen_cfg. **Not an `apex.freeze` spec_hash:** it is a plain per-file listing. For pointer only, `sha256(FROZEN.sha256)` = `866ce0741ff241dbd31382abd47810ebc9f50404269c29e2986c136192b08d03` (the file's own digest, computed by me, not a spec hash; full value in the JSON).
  Missing: a single `apex.freeze` spec hash with model_version, `n_variants_tried` (audit: about 33/60) and training-window end recorded together; the director's approval record; a live-feed (not replay) check that the injury snapshot timestamp precedes the cutoff.
- Known limitations: gain over Phase II is feature engineering (workload, Kalman role state, vacancy), not hierarchical shrinkage; validated at 1 h before tip only; production refits weekly on all completed rows of seasons >= 2019 including the current one (audited walk-forward used seasons < s);
  same-night EB difference < 1e-3; fallback to Phase II when any feature is non-finite; the minutes plugin consumes p_play so downstream distributions must be re-run before any switch.
- Promotion criteria (all required): (a) frozen protocol 7.1 met at its planned n; (b) paired improvement >= 0.005 log loss with the conservative cluster CI excluding 0 at the look's alpha; (c) no drift flag; (d) live-feed timestamp check; (e) downstream minutes/stat re-run; (f) independent audit of the prospective evidence; (g) director approval; (h) merged under a new model_version.
- Demotion criteria: paired mean difference worse than Phase II by >= 0.005 at >= 100 games, or fallback rate or drift flag in 7.1, or any change to a hashed file (resets looks).

## 6.2 `ncaam-v3.0-kf` (BB-E50, BB-E57), SHADOW
- Experiments: BB-E50 (**Inconclusive**), BB-E57 (**Replicated**, L1 out-of-era single look 2008-10, "with caveats"). Shadow approval: AUDIT_PHASE3_BASKETBALL, "APPROVED for shadow recording alongside ncaam-v2.0".
- Historical evidence: BB-E50 log loss 0.5356 vs tuned Elo 0.5281, -0.0075 [-0.0093,-0.0058] (also -0.0076 vs the auditor's re-tuned Elo); **vs best APEX model (Phase I logit_full) -0.0011 [-0.0023,+0.0001], below the pre-registered 0.002**, per season 2023 -0.0004, 2024 +0.0006, 2025 +0.0001, 2026 -0.0020, 2027 (partial) -0.0094.
  BB-E57 holdout 2008-10 (15,634 games): vs tuned Elo -0.0087 [-0.0113,-0.0060], vs Phase I logit -0.0029 [-0.0049,-0.0010] (logit refit on two seasons, handicapped); kf worse calibrated there (ECE 0.018 vs 0.007 Elo, 0.009 logit; home wins about 2 points above prediction in mid bins).
  Margin 80% interval coverage 0.788 (kf_T1v). Holm over 9 NCAAM primaries: 5.9e-15 (but below minimum, so Inconclusive).
- Prospective status: **0 records.** Wired in `labs/basketball/prospective.py` (SHADOW_NCAAM) via `labs/basketball/phase3/ncaam/shadow.py`; not yet recorded.
- Frozen spec: `labs/basketball/phase3/ncaam/refreeze_shadow/FROZEN_HASHES.json`, **spec_hash `20ae1cae29e7c792a666acc36ca98f18115db7357d0464b9b6d4dadc210d2622`** (27 files, apex.freeze, frozen_at 2026-12-15T23:24:47Z; the drifting shared manifest is excluded). The first freeze `6cf10690...` is superseded.
  `n_variants_tried` 669. Missing: nothing required for shadow; before any move beyond shadow, a year-end head refit rule and a calibration monitor on the live feed (the holdout showed home-advantage drift).
- Known limitations: audited gain is against tuned Elo; not established vs the Phase I logit; concentrated in non-conference and early-season games; heads refit weekly on all completed games including the current season (audit: seasons < s); no injuries or lineups; shadow records carry no `hours_to_tip` or `horizon` in `factors` (horizon must be derived, see 7.2).
- Promotion criteria: see 7.2; practical bar is a gross-failure and calibration monitor plus a decision that this is a robustness/ensemble candidate, because a gain of 0.002 vs the logit needs about 14,800 games (about 3 seasons at the 4,900 games per test season, my arithmetic) and the Elo comparison about 2,700.
- Demotion: any drift flag from `drift_flags` (7.2), or a paired mean difference worse than v2.0 by > 0.02.

## 6.3 BB-E29 points decomposition and the other Phase III player-performance experiments, RESEARCH only
- BB-E29 (attempts x Beta-Binomial): **Inconclusive**, -0.0159 [-0.0180,-0.0138] vs simple (minimum 0.02), -0.0193 vs boost. BB-E30..E33 (reb, ast, 3PA, 3PM) **Inconclusive**, -0.0004 / -0.0013 / -0.0024 / -0.0012, far below minima. BB-E20 (unconditional minutes) and BB-E21 (conditional minutes) **Inconclusive**; with p_play fixed the mixture is worse than the Phase II boost (+0.041).
- Frozen: `labs/basketball/phase3/perf/FROZEN.md` and `FROZEN.sha256` (core.py, run_folds.py, score.py, copula.py, pra.py hashes; not apex.freeze spec_hash); minutes freeze see 6.1. No plugin, no ledger records.
- Designation: **only BB-E29 is a research challenger** to the points distribution. No promotion path unless a new frozen spec, a new model_version, and a clearer gain (it misses its own minimum). Criteria: pre-register a prospective plan; compute the per-target sd of the per-game loss difference from the saved predictions before any look.

## 6.4 Tennis `tennis-v3.0-dyn` (TEN-E17..E26), RESEARCH (no plugin; "NOT in any prospective plugin; no audit" of the plugin)
- Audit: **TEN-E19 Inconclusive** (ATP stand-alone dynamic filter vs tuned Elo, -0.0038 [-0.0071,-0.0006] on 8,786 matches, Holm over 10 = 0.20), **TEN-E20 Inconclusive** (WTA, -0.0035, Holm 0.13), **TEN-E25 Replicated** (ATP 1996-99 frozen out-of-era look, -0.0046 [-0.0070,-0.0022], Holm 0.01, 4/4 seasons negative, 14,257 matches), **TEN-E26 Inconclusive** (WTA 1996-99, -0.0001).
  Stack in the production logistic: **TEN-E17 Rejected** (-0.0007 [-0.0020,+0.0006]), **TEN-E18 Rejected**. Totals/sets TEN-E21..24 Rejected (gains 0.003-0.004 CRPS vs minimum 0.03).
- **Not a challenger to production.** It beats the converged Elo benchmark, not `logit_strong`; the stack inside the logistic is Rejected. Designated CHALLENGER to the tennis BENCHMARK (Elo) only.
- Frozen spec: `labs/tennis/phase3/FROZEN.md`, FROZEN_HASHES.json, **spec hash `91c57b62def2b9f4a3d2e517a457474763787a2a22dac40f2a77df8cac346e82`**, frozen 2026-12-15T18:50:04Z; the audit found 14 of 15 hashes recompute (`research/hypotheses/phase3_tennis.json` edited after freezing), so it must be re-frozen under a new model_version
  before any evaluation; `n_variants_tried` is 480/481 in the experiment JSONs vs about 720 in the report (reconcile); ablations never run.
- Power (PROTOCOL_HOLDOUT): sd of per-match log-loss difference 0.230 for logit vs Elo; for a 0.004 gain about 26,000 matches (my arithmetic using that sd as proxy, not measured for this pair), i.e. well over ten tour seasons. Prospective use: calibration and gross-failure only.
- Promotion criteria: re-freeze, merge a plugin proposal, 3 looks at 0.5/0.3/0.2 of alpha 0.05, minimum effect 0.002 (pre-registered for these), independent audit, director approval. Practically unreachable in one season; pooled evidence over many seasons or out-of-era looks only.

## 6.5 NFL RESEARCH challengers
- **NFL-E36 key-number reweighting** (exact-margin pmf): primary compound model **Rejected** (+0.0049); the empirical per-margin reweight (-0.1266 [-0.155,-0.097] log score, fit on 2008-17, applied 2022-26; every test season -0.09 to -0.15; CRPS -0.020) is **Replicated as exploratory**. It is a recalibration layer for lattice-blind Gaussians (known Phase I finding, NFL-E07), not a better game model; win probability moves 0.005 on average.
  No FROZEN.md hash listing. Use: candidate recalibration layer for an exact-margin product that nfl-v2.0 does not publish. Promotion: pre-register as a primary, freeze with apex.freeze (fit window 2008-17 only), compute sd of per-game log-score difference from saved pmfs for the prospective n, independent audit.
- **Additive quantile regression** MATH-E34 (-0.39%, upper CI -0.14%), E35 (-0.39%, upper CI +0.005%), E36 (-0.15%, upper CI +0.51%; worse in 2024 and 2026), all **Replicated** only as non-inferior to the Phase II blend within +1%; no improvement claim. A cheap simpler alternative; no prospective plugin; no frozen spec required unless promoted.
  A simpler non-inferior model may replace a complex one only after a prospective non-inferiority look; not now.
- Not designated (examined, Rejected or Inconclusive): NFL structural simulator NFL-E23..E29 (only NFL-E28 passes minimum, Inconclusive by Holm 0.07, behind Phase II blend by 0.023); NFL team state-space NFL-E33..E35 Rejected; forecast-weather NFL-E37 Inconclusive (observed weather, -0.0499 vs -0.05), INT-E05 Inconclusive; NFL-E31 Inconclusive.

## 6.6 NBA game-outcome research (no challenger designated)
RAPM/WOWY BB-E39..E42, dynamics BB-E43, box prior BB-E44, subsets BB-E45, lineup synergy BB-E46: all **Inconclusive**, point estimates worse than tuned WOWY for win and margin. MATH-E26 (NBA kf_dyn, Inconclusive; +0.0264 worse than the Phase I Kalman MATH-E19). BB-E02/E03 stay as retrospective references.

## 6.7 MLB RESEARCH challenger
- **MLB-E25** dynamic hierarchical multinomial: **Inconclusive** (-0.00246 vs log5, minimum -0.005; vs Phase II multinomial -0.00020 [-0.00045,+0.00002]). Practically negligible. MLB-E23 correlated hits **Inconclusive**.
- No FROZEN.md. Nothing to promote before 2027; criteria for 2027 in 7.4.

---

# 7. Frozen prospective evaluation protocols (pre-registration of the evaluation, written 2026-12-15)

These apply PROTOCOL_HOLDOUT (sections 2-5), and the Phase III audit's approval conditions. Looks are scheduled, never continuous. Alpha budget: alpha_total 0.05 split 0.5/0.3/0.2, i.e. **0.025 at look 1 (planned n), 0.015 at look 2 (2n), 0.010 at look 3 (4n)**, two-sided, Holm over the Phase III primaries per (sport, metric).
Interim looks (2 and 3, and anything before the planned n) may stop a model only for futility or harm, never declare success. Intervals: cluster bootstrap by game and by date; the verdict uses the wider. The independent unit is the **game**. Only the auditor sets Validated.
A change to any hashed file, config, snapshot logic or model_version resets all look counters. Thresholds marked (proposed) are my proposals for the director to confirm before the first look; every other number is from PROTOCOL_HOLDOUT or the audits.

## 7.1 `nba-v3.0-pplay-shadow` vs Phase II p_play
- **Pairing rule:** same `event_id` (`nba-{game_id}:p{athlete_id}`), same horizon. Primary pair = the shadow's `p_play_v3` against the same record's `factors.p_play_phase2` (identical information instant); cross-check against the nba-v2.1 record on that event_id with the closest `information_cutoff`.
  One forecast per event_id: the latest shadow record with `hours_to_tip <= 2`.
- **Horizon rule:** primary population only where `factors.hours_to_tip <= 2` **and** `factors.fallback == False`. Earlier horizons (T-24h, T-6h, T-7d) are descriptive only. Fallback rows (recorded with the Phase II value and flagged) are excluded from the paired score but their rate is reported.
- **Outcome:** `outcomes.jsonl` `played` (True/False). Players without an outcome are excluded and counted. Metric: per-player log loss, difference v3 minus Phase II, clustered by game (and by date; wider interval wins).
- **Minimum n:** 100 games descriptive. Planned comparative n at look 1: about 470 games with an eligible record (audit: sd of the per-game mean loss difference 0.035; about 60 games detect the retrospective -0.0129, about 385 games detect 0.005 at alpha 0.05; scaling to look-1 alpha 0.025 gives about 470, (z 3.083/2.802)^2 x 385, my arithmetic); look 2 about 940 games, look 3 about 1,880 games (n x 2, n x 4). Pre-registered minimum effect 0.005.
- **Drift and monitoring flags** (proposed, report at every refresh from 100 games; flag action from 150 eligible games): fallback rate among eligible rows > 10%; share of NBA games with at least one eligible `hours_to_tip <= 2` record < 50% (timeline risk; scheduler runs at fixed local times); ECE of p_play_v3 > 0.02 (audit ECE 0.0047);
  mean predicted vs observed play rate differs by > 0.02; paired mean difference (v3 minus Phase II) > +0.005 at >= 100 games (harm); injury snapshot `retrieved_at` later than the information cutoff or missing; `model_source` or code hash differing from FROZEN.sha256; Phase II audit status text not Replicated. Any flag blocks a promotion look and goes in the report.
- **Success rule at the planned n (look 1 only):** point effect (v3 minus Phase II) <= -0.005 and the conservative (wider of game and date) interval at alpha 0.025 excludes 0. A gain below 0.005 is Inconclusive however significant. Looks 2 and 3 can only stop for futility or harm.

## 7.2 `ncaam-v3.0-kf` vs `ncaam-v2.0`
- **Pairing rule:** same `event_id` (`ncaam-{game_id}`), `in_eligible_population == True` (v2.0 forecasts only that population); one forecast per event per model; matched on the same horizon bucket. The shadow record has no `horizon` or `hours_to_tip`; derive the bucket from `event_start - information_cutoff`
  and also use the ledger `horizon` label if `apex.daily` assigns one (verify this before the first look: open item). **Primary horizon T-6h** (injury/lineup-free model, but consistent with PROTOCOL_HOLDOUT NCAAM rule), T-24h secondary.
- **Metric:** win log loss (primary), margin CRPS (secondary), 80% interval coverage (calibration). Paired differences v3 minus v2.0, clustered by game and by date.
- **Minimum n:** 100 games descriptive; 150 for drift flags (`drift_flags(min_n=150, max_ece=0.05, max_gap=0.04)`; worse than v2.0 by > 0.02 log loss). Comparative: the pre-registered minimum 0.002 versus the Phase I logit needs about 14,800 games; versus tuned Elo about 2,700 (audit). So **no comparative promotion look is expected within a season**; the prospective use is gross-failure and calibration only.
  Look schedule if the director insists: planned n 14,800, then 2x and 4x, at alpha 0.025/0.015/0.010.
- **Drift flags:** those in `drift_flags`; plus the monitored holdout weaknesses: mean predicted home win vs home rate gap, ECE in mid bins, new-team and missing-conference flags in `missing_information`, non-conference and early-season subsets reported separately (the gain is concentrated there).
- **Gate to anything user-facing:** none; no claim of improvement; shadow only beside v2.0.

## 7.3 Challenger protocol templates for the research candidates
- **tennis-v3.0-dyn:** re-freeze first. Pairing: same match `event_id`, tour-level main-draw only, same horizon; baseline = tuned Elo (recorded) and `logit_strong` (production). Minimum n 100 descriptive; comparative about 26,000 matches (proxy above); drift flag: ECE > 0.03 (proposed), mean prediction vs outcome rate gap > 0.03 (proposed). No promotion test possible within a season.
- **NFL key-number reweight:** pairing by game; per-game log score of the exact-margin pmf vs the Gaussian pmf of nfl-v2.0; minimum n to be derived from the saved pmfs before freeze; regular-season games only, one forecast per game from the next week after approval, horizon T-7d plus T-24h.
- **Additive QR (NFL players):** pairing by player-game; players clustered by game; non-inferiority margin +1% of the Phase II blend; minimum n to be computed from saved predictions (E36's upper CI was +0.51%).
- **BB-E29 points:** pairing by player-game, clustered by game, `hours_to_tip <= 2` population for the participation-dependent part; minimum effect 0.02 CRPS; n to be derived.

## 7.4 MLB 2027
- Start at opening day 2027 only for events not yet started. Freeze (apex.freeze, FROZEN.md with model_version, n_variants_tried, baselines) before opening day. Pairing by `event_id`, announced-starter horizon; baseline tuned Elo/log5.
  Win-probability gain MLB-E01 needs about 11,665 games (about 4.8 seasons) at alpha 0.05, so prospective MLB is for calibration and run-distribution coverage (>= 246 games for an 80% interval within +/-0.05); the starter-value run model (MLB-E24) gain 0.0057 CRPS is larger and a better prospective target.

---

# 8. What evidence would trigger promotion (general)

A challenger moves from SHADOW to PRODUCTION (or replaces a production component) only if **all** hold: (1) a frozen spec with an `apex.freeze` spec hash and a new, unique model_version; (2) the planned number of independent events and dates in section 7 reached with the paired, same-event_id, same-horizon design; (3) look-1 alpha 0.025 (0.015, 0.010 for later looks), Holm over the family,
the wider of game and date cluster intervals; point effect at or beyond the pre-registered minimum, in at least the larger part of the seasons/months covered; (4) no drift flag or fallback rate breach; (5) an independent audit of the prospective evidence; (6) director approval; (7) the more complex model is justified only if it beats its benchmark by the minimum effect; a simpler non-inferior model may replace a complex one after a non-inferiority look.
Demotion or removal: a production component whose audit status is later downgraded, a gross-failure flag (worse than benchmark by >= 0.02 at 200-400 events), a calibration failure (ECE or coverage out of tolerance at the stated n), or a data feed breach (snapshot after cutoff, schedule field carried forward) triggers review.
Nothing in this file changes any audit status or ledger record.

# 9. Open items that block promotion beyond what is already approved
1. No production model (NBA, NCAAM, NFL, tennis, MLB) has an `apex.freeze` spec hash; the only shadow and challenger freezes are in sections 6.1-6.4. 2. Tennis `tennis-v3.0-dyn` freeze is stale (hypotheses file edited; n_variants_tried mismatch). 3. NFL and MLB specs have no FROZEN.md listing at all.
4. nba-v3.0-pplay-shadow lacks a single spec hash; live-feed snapshot timestamp check not done. 5. ncaam-v3.0-kf shadow records have no hours_to_tip/horizon in factors; verify the ledger horizon label. 6. Tennis games score only through the plugin outcome path; no in-scope tennis ledger record exists yet.
7. The NFL schedule QB field looks carried forward; QB-dependent player forecasts are not confirmed starters. 8. The designated models are published at horizons (T-7d to T-6h) for which the injury-report evidence was not backtested (1 h before tip).
