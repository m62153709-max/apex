# Prospective forecasting and the forecast ledger

Retrospective backtests, however careful, are done by people who have seen the data. APEX therefore records forecasts
**before events happen**, in an append-only, hash-chained ledger, and scores them afterwards. Only that evidence (level L2 in
`research/PROTOCOL_HOLDOUT.md`) can ever support the word "validated". Code: `apex/ledger.py`, `apex/daily.py`,
`apex/reconcile.py`, `apex/prospective.py`, `apex/prospective_models.py`.

**Status.** The ledger is small and young, and no model can be rated yet. Current counts are generated, not typed:
`python ops/release/stats.py` (and the README statistics block). Read every prospective number with the "records versus
independent events" distinction in section 5.

## 1. What a record contains

Required keys (`ledger.REQUIRED`): `event_id`, `sport`, `event_start`, `description`, `model_version`, `experiment_id`,
`information_cutoff`, `distribution`, `assumptions`, `missing_information`, `limitations`, `factors`, `data_completeness`.
Plugins add `kind` (`game` or `player`), `lab`, and `horizon`. The ledger adds, and the caller cannot set:
`generated_at` (the ledger's own UTC clock), `seq`, `prev_hash` and `hash`.

A record is forecast-only. It says what the model believed, with what information, under which assumptions, what was
missing and what the limitations were, and it names the experiment (and that experiment's audit status) behind the model.

## 2. Hash chain

Each record's hash is the SHA-256 of its canonical JSON (sorted keys) excluding the `hash` field:

$$ h_i = \operatorname{SHA256}\big(\operatorname{json}(r_i \setminus \{\text{hash}\})\big), \qquad
r_i \ni \text{prev\_hash} = h_{i-1},\; h_{-1} = 0^{64}, \; \text{seq} = i. $$

`ledger.verify()` recomputes every hash and checks, for every record: contiguous `seq`, `prev_hash` equal to the previous
hash, a matching hash, and `generated_at < event_start` (no forecast generated after the event began). Editing or deleting
any record breaks the chain at that point. The same check is re-implemented in TypeScript (`web/lib/ledger.ts`), and a web
test confirms a chain written by the Python code verifies there.

Writes happen under an exclusive `flock` on the file. On macOS the ledger files additionally carry the user *append-only*
flag (`uappnd`), so even the owner cannot rewrite them without first clearing it. This is a guard against accidents, not against a privileged attacker.

## 3. No backdating, no second chances

- `generated_at` is stamped by the ledger from the machine clock; a record that arrives with its own value has it replaced.
- A forecast is **refused** if its event has already started (`event_start` must be later than now) or if its
  `information_cutoff` is in the future, or if a required key is missing. Guards raise `LedgerError` explicitly; they are not
  `assert`s, so they survive `python -O`. (An earlier version used `assert`s and let the caller set `seq`; the Phase I and II audits found this and it was fixed, with regression tests in `tests/test_audit_defects.py`.)
- The key is `(event_id, model_version, horizon)`. **The first record for a key stands**; later attempts return the original
  record and write nothing. A new vintage needs a new horizon tag or a new `model_version`.
- One malformed item in a batch is refused and counted; it does not drop the rest (`record_many`).
- Model changes require a new `model_version` (and a new frozen specification if the model is to be evaluated; see EVALUATION.md).

Unavoidable weaknesses, stated plainly: `generated_at` relies on the local machine clock (there is no external timestamp
authority); `information_cutoff` is asserted by the plugin and checked only for being in the past; and the project ran without version control for
most of its life, so hash anchors were not independently timestamped until the public repository exists.

## 4. Anchors, outcomes and reconciliation

**Anchors.** `ledger.anchor()` appends `{at, count, head}` to `anchors.jsonl`, pinning the head hash and the record count. After
an anchor, truncation or rewriting of the earlier chain is detectable (`verify` checks the anchored record's hash). Limits: the
anchors file is not itself chained, `verify` passes if it is absent, and records after the last anchor can be truncated
undetected. **Anchors only protect if they are stored somewhere the writer cannot quietly rewrite**, for example the public git history. The daily cycle writes one anchor per cycle.

**Outcomes.** Outcomes are stored in a *separate* chain (`outcomes.jsonl`) keyed by `event_id`; the first recorded outcome stands.
`record_outcomes` ignores any outcome for an event whose `event_start` is still in the future, so a result cannot be entered
before it can exist. Forecasts are never modified. Outcomes carry their `source` URL and `recorded_at`.

**Reconciliation.** `apex.reconcile` finds game forecasts whose events started more than three hours ago and have no outcome,
fetches final scores through `apex.data.fetch` (nflverse schedules for NFL, ESPN public scoreboards for NBA and NCAAM,
each with provenance), and records them. Player outcomes (`played`, minutes, stat lines) come from each lab's plugin
`outcomes(pending)` at least four hours after the start. Tennis outcomes are resolved by the tennis plugin; tennis events outside the backtested population (not tour-level main draw) are excluded from verdicts (`research/PROSPECTIVE_NOTES.md` records the one such forecast, which stays in the ledger and is scored).

## 5. Horizons

Each forecast is tagged by hours to start at recording time: `T-6h` (at most 6 h), `T-24h`, `T-7d` (at most 168 h) or `early`. A
model can therefore have several vintages of the same event, and scoring is done **per horizon**
(`apex.prospective.build` groups by sport, model version, horizon and kind). The primary horizon is `T-6h` for NBA and NCAAM
(the injury report is known); `T-24h` is secondary. A model evaluated retrospectively at one cut-off (for example the NBA
participation model, evaluated at one hour before tip) must be compared with its baseline at that horizon (for the BB-E19 shadow model the auditor requires the record with `hours_to_tip` of at most 2 for the primary paired comparison); earlier records
are descriptive. Comparisons between model versions are **paired on shared `event_id` and horizon**, never across different events.

## 6. Independent events versus records

Records are not independent observations. A single NBA game generates a game record plus dozens of player records, each
with several statistics, at up to four horizons. Five statistics for ten players in one game are about *one* game
cluster, not 50 data points. The ledger reports, per model version and target (`artifacts/export/prospective_models.json`):

- `n_records`, `n_games` (distinct games), `n_dates` (distinct slates), and `design_effect_records_per_game`;
- the headline metric with a **game-clustered** and a **date-clustered** bootstrap interval (2000 resamples; the verdict
  uses the wider);
- calibration: PIT histogram, $z$ mean and sd for Gaussians, 50/80/90% coverage with a game-clustered interval.

Language rule for every report: "n = X games (Y records) on Z dates".

A reminder of how much smaller the independent count is than the record count: in the README statistics block the number of
forecast records is several times the number of distinct events, and the number of distinct event dates is smaller again.

## 7. Power: what can and cannot be learned

For a paired comparison of challenger and baseline per-game log loss, with $\alpha = 0.05$ and power 0.8,

$$ n = \left(\frac{(z_{1-\alpha/2} + z_{0.8})\, \text{sd}_{\text{diff}}}{\delta}\right)^2 , $$

with $\text{sd}_{\text{diff}}$ measured from saved retrospective predictions (`research/PROTOCOL_HOLDOUT.md`, section 4):

| Sport / task | sd of per-game log-loss difference | min effect $\delta$ | games, $\alpha=0.05$ | games, $\alpha=0.005$ | seasons at one season's volume |
|---|--:|--:|--:|--:|---|
| NBA win, injury-aware vs base (BB-E17) | 0.087 | 0.003 | 6,601 | 11,196 | 5.4 / 9.1 |
| NBA win, roster-aware vs base | 0.162 | 0.003 | 22,888 | 38,819 | 19 / 32 |
| NFL win, Elo variants (NFL-E01) | 0.155 | 0.005 | 7,495 | 12,711 | 28 / 47 |
| MLB win, logit vs Elo (MLB-E01) | 0.077 | 0.002 | 11,665 | 19,784 | 4.8 / 8.1 |
| MLB win vs Elo with starter | 0.0385 | 0.001 | 11,635 | 19,733 | same |
| Tennis winner, logit vs Elo (TEN-E01) | 0.230 | 0.005 | 16,609 | 28,169 | about 10 / 17 |

Consequences, stated in the protocol:

1. **Win-probability gains of the size seen retrospectively (0.002 to 0.01 log loss) cannot be confirmed prospectively within a
   season for any sport.**
2. Prospective evidence is useful for (i) calibration and detection of gross failure (a model worse than baseline by 0.02 or more can be flagged at about 200 to 400 events), (ii) larger-effect targets such as player minutes, participation
   and quantile targets, where $\text{sd}_{\text{diff}}/\delta$ is much smaller (for the NBA participation model the per-game
   sd is 0.035: about 60 games detect the retrospective gain of 0.0129 against the Phase II model and about 385 a 0.005 gain; the empirical-Bayes part alone, 0.0020, is smaller still), and (iii) pooling over many seasons.
3. Minimum independent events before **any** per-model performance claim: 100 games for descriptive calibration; the table
   above for comparative claims. For an 80% interval coverage claim within $\pm 0.05$, at least 246 independent clusters.
4. **Looks are scheduled**: at the planned $n$, then at $2n$ and $4n$ (at most three), with alpha spending 0.5/0.3/0.2;
   interim looks can stop a model for futility or harm but never declare success.

## 8. How a model enters the ledger

1. Retrospective evidence is audited (AUDITING.md) and the director agrees.
2. The spec is frozen (`apex.freeze`); `model_version` is new.
3. A plugin proposal is merged under that version. Candidates start in **shadow mode**: recorded beside the incumbent, never in
   its place, with fallback to the incumbent on any failure and the fallback flagged. Shadow plugins in the code
   include `nba-v3.0-pplay-shadow` (BB-E19 participation) and `ncaam-v3.0-kf` (BB-E50, E57). Both were approved for shadow recording by the auditor with conditions (hash coverage, replay equal to the cached features (bit for bit for the participation features, to 1e-9 for the NCAAM signals), horizon matching, and no claim of improvement). Neither model's retrospective status is above Replicated (BB-E19) or Inconclusive with a Replicated holdout caveat (BB-E50, E57); the NCAAM expected gain over the Phase I logistic model would need about 14,800 games to detect at 0.002, so only gross-failure and calibration monitoring is possible.
4. The daily cycle records forecasts only for events that have not started; there is no retroactive entry.
5. The audit status of the supporting experiment is read at forecast time and written into the record.

## 9. Reading the current prospective results honestly

At the time of writing the largest scored sample for any model version is a handful of independent games on a single slate,
far below the 100-game descriptive minimum and the thousands needed for comparative claims. Win log loss values around 0.61
to 0.62 on such samples are compatible with many models and say nothing about which is better. The player-level coverage
numbers pool several records per game and come from very few games. The right conclusion today is "too few to judge", and
the README says so.
