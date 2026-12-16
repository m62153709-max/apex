# APEX — Autonomous Quantitative Sports Research Laboratory

**An autonomous multi-agent research platform for probabilistic sports forecasting, statistical modelling, scientific simulation, and prospective model evaluation.**

> Research only. No betting advice, no wagering features, no guarantee of accuracy. No model here is prospectively validated.

**The question.** How accurately can sporting outcomes and individual performances be predicted from public data, mathematical
modelling and machine learning, and where does knowledge end? Accuracy, calibration and honesty about uncertainty come
first; whether any market is beatable is not the goal.

**What it is.** A research system that covered NBA, NCAA men's basketball, NFL, MLB and tennis and is now focused on the NBA (see [strategy](#current-strategy-nba-specialisation)). A team of role-specialised AI
agents (under human direction) pre-registers experiments, builds models, and scores them with proper scoring rules; a
separate **independent auditor** re-scores, tries to find leakage, and may reject any result; and an automated cycle writes
forecasts to a **tamper-evident, hash-chained ledger before events happen**, so that models can eventually be judged on data nobody could have tuned on.

**What it found, in one paragraph.** Simple, well-tuned baselines are very hard to beat. Phase II baselines that ignored teammate absences
exaggerated gains by up to about three times. Most Phase III structural models (dynamic state-space ratings, hierarchical Bayes, structural
simulators, lineup models) did not beat tuned baselines; what held up was mostly about *information* (who plays, who starts, how many opportunities) and a few
well-estimated dynamic filters, with effects too small to confirm prospectively within a season. The prospective ledger is far
too young to rate any model. Phase IV (NFL and NBA player work, audited; MLB and tennis, not yet audited) repeated the pattern: information
about who plays and in what role carries the signal, and structure on top of a strong equal-information baseline mostly does not
(see below). See [Findings](#selected-empirical-findings) and [docs/FINDINGS.md](docs/FINDINGS.md).

## Current strategy: NBA specialisation

**What.** On 2026-12-16 the project changed from five sports in parallel to **one primary sport, the NBA**, with the NFL as fallback.
`ops/focus.json` records the decision: the tennis lab and the NCAAM plugin (including the shadow `ncaam-v3.0-kf`) are paused; the NFL lab runs only
passively (cheap archiving and the `nfl-v2.0` forecasts continue); the intelligence lab keeps archival collectors only. Nothing was deleted: code,
data, research records and old ledger entries stay as they were. Research agents are assigned to NBA components (participation, minutes, usage,
stat distributions, joint dependence, report timing, prospective data pipeline). Rationale and sources: [docs/STRATEGY.md](docs/STRATEGY.md) and
[docs/NBA_ARCHITECTURE.md](docs/NBA_ARCHITECTURE.md).

**Why the NBA.** It is the only sport here with a large effect that can be resolved prospectively: whether a player plays, given the official injury report
(dropping a player's own report status costs +0.143 log loss in the Phase IV ablation, BB-E59, audited Replicated on seen seasons), at about 49 games a week
and with daily information flow. The audited NFL headroom is thin and the sport is dormant after early February. A single sport also means that the
prospective ledger can accumulate enough independent events in one place.

**The data gate.** Specialising is only useful if outcomes arrive. After the ESPN pause (automated extraction of ESPN is paused, see
[DATA_SOURCES.md](DATA_SOURCES.md)) there is **no cleared, authorised free source of NBA final scores and player box scores** for new games. Free and cleared today:
the official injury-report PDFs, an expected-lineups archive, and partial scores (about 40% of games). The gate in `ops/focus.json` is a **deadline of 2027-01-15**: if by then
a cleared, authorised source of NBA final scores and player box scores is feeding outcome reconciliation, the NBA stays primary; otherwise **the NFL becomes
primary** (it is fully covered by open data). Closing the gap needs a decision by the maintainer (an account on a free tier, or a small paid month of a data provider);
none has been made. Details are in [DATA_SOURCES.md](DATA_SOURCES.md).

**Honest status.** The NBA live layer (`labs/basketball/prospective_live.py`) runs without ESPN and was approved to wire by the independent auditor, which is a check on the
plumbing and not a model validation. Forecasting depends on a results source: model features go stale as completed results stop arriving, every record says so,
and the layer refuses to forecast once results are more than 10 days old (about 2026-12-25 at current staleness). The **daily NBA research report** (`ops/daily_report.py`,
the dashboard page `/daily`) applies strict gates and may well say **"insufficient evidence"**; on its first run (2026-12-16) it did exactly that. No NBA model is
validated, and the ledger has too few resolved games to rate any model.

| | |
|---|---|
| ![Command Center](docs/images/command-center.png) | ![Upcoming forecasts](docs/images/upcoming.png) |
| ![Player distributions](docs/images/players.png) | ![Model comparison](docs/images/model-comparison.png) |
| ![Prospective models](docs/images/prospective-models.png) | ![Operations](docs/images/operations.png) |
| ![Leaderboard](docs/images/leaderboard.png) | |

*The local research terminal (`web/`). Screenshots, where shown, may use the synthetic demo data (`examples/demo_data`), which is labelled as such in the app.*

## Contents

[Capabilities](#key-capabilities) · [Architecture](#system-architecture) · [Methodology](#modelling-methodology) · [Statistics](#verified-statistics) ·
[Strategy](#current-strategy-nba-specialisation) · [Findings](#selected-empirical-findings) · [Negative results](#negative-and-inconclusive-findings) · [Historical vs prospective](#historical-versus-prospective-evaluation) ·
[Auditing](#independent-auditing) · [Forecast workflow](#automated-forecasting-workflow) · [Install](#install-and-usage) · [Structure](#repository-structure) ·
[Data](#data-and-licensing) · [Limitations](#known-limitations) · [Roadmap](#research-roadmap) · [AI-assisted](#ai-assisted-development) · [Docs](#documentation)

## Key capabilities

- **Probabilistic forecasts, not picks.** Win probabilities, margin and total distributions, player participation, minutes and
  stat distributions (count and quantile), each with a stated information cutoff, assumptions and limitations.
- **Proper scoring and calibration.** Log loss, Brier, CRPS (Gaussian, discrete, level-weighted quantile), coverage, PIT,
  reliability; date-, game- and player-clustered bootstrap intervals; Holm multiplicity control; pre-registered minimum effects.
- **A library of models, honestly labelled.** Elo and margin-of-victory ratings, Kalman and assumed-density state-space filters,
  empirical-Bayes and Laplace-approximate hierarchical models, participation and minutes mixtures, negative-binomial and
  compound-score distributions, Gaussian copulas, Markov-chain and Monte Carlo simulators. See [docs/MODELS.md](docs/MODELS.md).
- **Independent audit.** Rerun, rescore, perturb-the-future leakage tests, stronger comparators; only the auditor can award
  Replicated.
- **Prospective ledger.** Append-only, SHA-256 hash-chained forecasts with anchors, no backdating, first-record-wins, a separate
  outcome chain, and independent-event accounting.
- **Automated cycle.** Six scheduled cycles a day: record, reconcile, anchor, score.
- **Research terminal.** A read-only Next.js app: upcoming forecasts, player distributions, model comparison, prospective
  performance, scheduler health.

## System architecture

```mermaid
flowchart LR
    SRC["Public data sources<br/>nflverse, sportsdataverse, Retrosheet,<br/>tennis match data, NBA injury reports, Open-Meteo<br/>(ESPN paused)"] --> F["apex.data.fetch<br/>cache, SHA-256 manifest, licence"]
    F --> LABS["labs/ research code<br/>basketball, football, baseball,<br/>tennis, intelligence, mathematics"]
    LABS --> E["apex.experiment.save<br/>predictions + metadata"]
    E --> S["apex.scoring<br/>proper scores, clustered bootstrap"]
    S --> R["research/ record<br/>experiments, reports, leaderboard"]
    AUD["Independent auditor<br/>labs/audit/"] -->|"rescore, leak tests, verdicts"| R
    LABS --> PL["labs/*/prospective.py<br/>plugins"]
    PL --> D["apex.daily<br/>6 cycles per day"]
    D --> L[("Forecast ledger<br/>hash chain + anchors")]
    D --> RC["reconcile and prospective<br/>outcomes, scoring"]
    RC --> L
    R --> W["web/ terminal<br/>(read-only)"]
    L --> W
    RC --> W
```

## Multi-agent research architecture

```mermaid
flowchart TB
    H["Human founder<br/>sets mission, limits, decisions"] --> DIR["Research director<br/>lead agent"]
    DIR --> BB["Basketball"]
    DIR --> FB["Football"]
    DIR --> BS["Baseball"]
    DIR --> TN["Tennis"]
    DIR --> IN["Intelligence"]
    DIR --> MA["Mathematics"]
    DIR --> RP["Replication"]
    DIR --> LI["Literature"]
    BB & FB & BS & TN & IN & MA & RP --> PRE["Pre-register<br/>then frozen test run"]
    PRE --> AU["Independent auditor<br/>never audits its own work,<br/>may reject any finding"]
    AU -->|"Replicated, Inconclusive, Rejected"| REC["Research record"]
    AU -->|"approves shadow candidates"| DIR
    DIR -->|"plugin proposal"| LEDGER["Prospective ledger"]
    PROD["Product agent<br/>terminal"] --> TERM["web/ terminal"]
    REC --> TERM
    LEDGER --> TERM
```

Roles are defined in `.claude/agents/`; the protocol every agent follows is in [`research/PROTOCOL.md`](research/PROTOCOL.md) and its
Phase II, Phase III and holdout addenda. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Modelling methodology

1. **Pre-register** the splits, baseline, primary model, metric and minimum meaningful effect before any test metric is computed.
2. **Chronological evaluation only**: train, validation (selection), then test; walk-forward refits; every feature knowable before the event.
3. **Fair baselines**: tuned as hard as the challenger, on the same validation data, with the same information. Grid edges are defects.
4. **Distributional targets**: score the whole forecast distribution with proper rules; report calibration and coverage.
5. **Quantify uncertainty**: clustered bootstrap by date, game and player; Holm over the family; record the number of variants tried.
6. **Freeze and look once**: promising specs get a hash-frozen specification, one out-of-era holdout look, and only then a prospective plugin, first in shadow mode.
7. **Audit independently**, then **wait for the ledger**. Retrospective results on seen seasons cannot validate a model.

Details: [docs/EVALUATION.md](docs/EVALUATION.md), [docs/MODELS.md](docs/MODELS.md).

## Tech stack

Python 3.12, `uv` · NumPy, SciPy, pandas, statsmodels, scikit-learn, XGBoost, DuckDB, PyArrow, matplotlib · pytest ·
Next.js 16, React 19, TypeScript · macOS `launchd` for the scheduler · GitHub Actions CI. No MCMC, deep learning or paid APIs are used.

## Verified statistics

Generated from the repository's own files by `python ops/release/stats.py --write-readme` (verify with `--check`). Nothing in
this block is typed by hand. The 11 "Validated" in Phase I are retrospective labels on seen seasons from the first audit (see
[Independent auditing](#independent-auditing)); no model is prospectively validated.

<!-- STATS:BEGIN -->
<!-- stats:experiments:begin -->
**Experiments: 217** (each is one pre-registered comparison against a baseline; audit status is the independent auditor's verdict, set only after the auditor re-scores the saved predictions).

| Phase | Experiments | Validated | Replicated | Inconclusive | Rejected | Awaiting audit |
|---|--:|--:|--:|--:|--:|--:|
| I | 62 | 11 | 15 | 11 | 25 | 0 |
| II | 58 | 0 | 22 | 28 | 8 | 0 |
| III | 71 | 0 | 10 | 38 | 23 | 0 |
| 4 | 26 | 0 | 5 | 8 | 7 | 6 |
| **All** | **217** | **11** | **52** | **85** | **63** | **6** |

Awaiting audit means the author's status stands and no independent audit file exists yet: Phase 4: 2 Inconclusive, 4 Rejected.

Phase III by workstream (BB basketball, NFL, MLB, TEN tennis, MATH mathematics, INT intelligence): BB 21 Inconclusive, 2 Replicated; MATH 3 Inconclusive, 8 Rejected, 4 Replicated; MLB 3 Inconclusive, 3 Replicated; NFL 8 Inconclusive, 9 Rejected; TEN 3 Inconclusive, 6 Rejected, 1 Replicated.
<!-- stats:experiments:end -->

<!-- stats:crosscheck:begin -->
Cross-check against `artifacts/export/leaderboard.json` (217 entries): consistent.
<!-- stats:crosscheck:end -->

<!-- stats:ledger:begin -->
**Forecast ledger** (counts only; last record written 2026-12-16 UTC; hash chain verified over 1885 records; 13 anchors):

- 1885 forecast **records** = 975 **distinct events** on 9 **distinct event dates**, from 10 model versions. Records are not independent: one game produces many player and horizon records.
- 214 outcome records; 214 forecast events have a recorded outcome (281 forecast records, on 3 event dates).

| Sport | Records | Distinct events | Distinct event dates |
|---|--:|--:|--:|
| nba | 1184 | 539 | 5 |
| ncaam | 368 | 119 | 5 |
| nfl | 332 | 316 | 6 |
| tennis | 1 | 1 | 1 |
<!-- stats:ledger:end -->

<!-- stats:prospective:begin -->
**Prospective performance so far** (scored games = independent games with a recorded outcome; 100 games is the protocol minimum even for descriptive calibration, and far more are needed for any comparative claim):

| Model version | Sport | Forecast records | Scored games | Event dates | Win log loss (games) | Reading |
|---|---|--:|--:|--:|---|---|
| `basketball-nba-logit+ridge-v1` | nba | 13 | 11 | 1 | 0.620 (11) | too few to judge |
| `basketball-ncaam-logit+ridge-v1` | ncaam | 46 | 27 | 2 | 0.393 (27) | too few to judge |
| `nba-v2.0` | nba | 273 | 11 | 1 | 0.612 (11) | too few to judge |
| `nba-v2.1` | nba | 574 | 0 | 0 | n/a | too few to judge |
| `nba-v3.0-pplay-shadow` | nba | 324 | 0 | 0 | n/a | too few to judge |
| `ncaam-v2.0` | ncaam | 212 | 26 | 2 | 0.300 (26) | too few to judge |
| `ncaam-v3.0-kf` | ncaam | 110 | 0 | 0 | n/a | too few to judge |
| `nfl-gamemodel-v1.0` | nfl | 17 | 1 | 1 | 0.356 (1) | too few to judge |
| `nfl-v2.0` | nfl | 315 | 0 | 0 | n/a | too few to judge |
| `tennis-v2.0` | tennis | 1 | 0 | 0 | n/a | too few to judge |

No model has enough scored events for a prospective performance claim: the largest scored sample is 27 independent games, below the 100-game minimum, and no sample spans more than 2 event date(s).
<!-- stats:prospective:end -->

<!-- stats:tests_python:begin -->
**Tests:** 136 Python tests collected (`uv run pytest`).
<!-- stats:tests_python:end -->

<!-- stats:tests_web:begin -->
**Web tests:** 32 test cases (`cd web && npm test`).
<!-- stats:tests_web:end -->
<!-- STATS:END -->

## Selected empirical findings

All retrospective, on previously examined seasons, from independent audit rescoring (negative = better than the baseline).
Not betting advice; none is prospectively validated. Full detail: [docs/FINDINGS.md](docs/FINDINGS.md).

- **Knowing who plays is the most reliable signal.** NBA participation from the official injury report plus teammate absences
  (BB-E09) was Replicated, at about a third of the size first claimed once the baseline was given the same absence information.
- **Roster-aware NBA team strength** (BB-E17, BB-E18, Replicated) improved log loss by 0.0064 over an injury-adjusted comparator and margin CRPS by 0.113 over a context-only comparator; against the injury-adjusted comparator the margin gain is 0.029 with an interval that includes 0.
- **Workload times matchup** works for counts: MLB pitcher strikeouts (MLB-E08, E20) and most NFL player distribution experiments (NFL-E12 to E20) beat
  the auditor's own-history challengers; the gain is mostly workload and lineup knowledge.
- **A dynamic tennis rating** beats a converged Elo by 0.0035 to 0.0046 log loss. Only the out-of-era 1996-99 ATP look (TEN-E25, 0.0046) is Replicated; the 2024-26 versions (TEN-E19, E20) are Inconclusive after Holm correction, and the WTA out-of-era look is null.
- **A conference-hierarchical NCAAM filter** beats a tuned Elo by 0.0075 (BB-E50, Inconclusive overall; BB-E57 Replicated on a 2008-10 out-of-era holdout for the tuned-Elo comparison only) but not detectably the stronger Phase I logistic model (-0.0011, interval includes 0). It is a shadow candidate only.
- **Cheap baselines are competitive**: a penalised additive quantile regression is non-inferior (within 1%) to the Phase II boosted and Monte Carlo player-yardage models.

**Phase IV (2026-12-16; independent audit of the NFL and NBA player work; all seen seasons, nothing Validated).** Of the 20 audited Phase IV experiments
(NFL-E40 and E42 to E53, BB-E59 to E65; counted from `research/audits/*.json`): 0 Validated, 5 Replicated, 8 Inconclusive, 7 Rejected.
- **NBA: own report status is the dominant information source for participation.** Dropping a player's own injury-report status costs +0.143 log loss (BB-E59, Replicated, player-clustered interval 0.135 to 0.151);
  role history +0.0049 and teammate vacated minutes +0.0028 are small by comparison (these are unique incremental values; a shuffle ablation shows the model relies on role history more than removal suggests).
- **NBA minutes** depend on role history (+0.125 CRPS) and teammate vacated minutes (+0.100); own status adds nothing once the player plays (BB-E60, Replicated).
- **NBA horizon curve** (BB-E65, Replicated retrospectively): log loss rises from 0.2035 at one hour before tip to +0.021 (3 h), +0.043 (6 h), +0.078 (12 h), +0.087 (24 h) and +0.151 with no report. Report timing is the largest controllable information variable; there is no prospective evidence yet.
- **NBA player stat distributions.** An additive quantile regression improves points CRPS by about 1.4% (BB-E63, Inconclusive); the claimed 3PM gain was an artefact of a handicapped baseline and reverses against a fair one.
  Opponent adjustment (BB-E62) is Rejected (best -0.06% against a 0.5% minimum). The structural form points = pts3 + 3 x 3PM improves the joint energy score by about 0.7% (BB-E64, Inconclusive); the gain comes from the structure, not from a copula.
- **NFL: a Gaussian copula for within-game dependence** is Replicated, scoped to four of five pair types on 2008-11 data (targets x receptions did not replicate) (NFL-E52).
  **A key-number reweight of the margin distribution** is Replicated on 2000-02 data (-0.167 log score) as a *recalibration* of a lattice-blind Gaussian, not a better game model (NFL-E53).
- **NFL structural simulator versus an equal-information baseline: the simulator loses** on six of seven targets (Rejected) and is Inconclusive on pass attempts. Caveat from the audit: the baseline received about 1,180 tuning evaluations and the simulator 2, so this is a conservative test of the simulator, not proof the class is inferior.
- **MLB event-level simulator** (MLB-E26 to E29): no better than the Phase II logistic with starter (+0.0020 log loss); author statuses Rejected or Inconclusive. **Tennis filter ablations** (TEN-E27, E28): time evolution and hierarchy carry the filter; full filter versus the strongest Elo -0.0035 to -0.0039, Inconclusive after Holm.
  These MLB and tennis results are **author statuses and have not yet been independently audited**.

## Negative and inconclusive findings

These are as important as the positives and are kept in the record.

- **Phase II baselines exaggerated gains by up to about three times.** Baselines that ignored teammate absences made basketball player gains look much
  larger than against a fair comparator. This is why all quoted numbers are the auditor's.
- **Most Phase III structural models did not beat tuned baselines.** the mathematics workstream's dynamic strength filters did not beat a tuned Elo by the registered minimum in NBA, NFL, MLB, ATP or WTA (MATH-E26 to E30; the tennis stand-alone filter, TEN-E25, is the exception);
  the NFL structural workload simulator was worse than the Phase II models on every target; NFL team state-space models were worse than QB-aware Elo;
  stint-based RAPM and lineup synergy gave no game-level gain; integrating hyperparameter uncertainty and conformal recalibration changed almost nothing.
- **Hierarchical shrinkage mattered little.** In the NBA participation model it was worth about 0.002 log loss, below its own minimum; the real gain was feature engineering.
- **Public-information signals did not help**: late NBA news and expected NFL quarterback changes (intervals include 0); forecast wind for NFL totals fails multiplicity control.
- **Tennis**: the serve/return state-space model gave no winner gain over a strong Elo; the dynamic stack added nothing beyond the stand-alone filter.
- **Reproduced literature effects that add nothing to forecasts**: hot hand, NFL bye week, eastward jet lag, weighted Elo.
- **Apparent wins that did not survive scrutiny**: a $-0.99\%$ pooled conformal gain was an artefact of pooling (85% from one file; experiment-level mean $-0.14\%$, interval includes 0; Inconclusive); a $-0.127$ NFL log-score gain (NFL-E36) was real and out of sample but exploratory, and only shows that a Gaussian cannot represent the score lattice, not a better game model.
- **Win-probability gains of 0.002 to 0.01 log loss cannot be confirmed prospectively within a season** in any sport (thousands of games are needed).
- **Phase IV**: the NFL structural simulator lost to a strong equal-information baseline (with a tuning-budget caveat); NBA opponent adjustment and the claimed 3PM quantile gain did not survive; a baseline-handicap defect was found by the auditor in BB-E63 and several statuses were changed (BB-E62 to Rejected, NFL-E47 to Inconclusive).

## Historical versus prospective evaluation

| | Historical (backtest) | Prospective (ledger) |
|---|---|---|
| What | Predictions for past seasons made with data before each event | Forecasts recorded before the event, then scored when it ends |
| Risk | Researchers have seen the test seasons; selection and leakage are possible | Cannot be tuned on: the outcome did not exist |
| Used for | Finding and ranking ideas; audited as Replicated, Inconclusive or Rejected | The only evidence that can support "validated" |
| Status here | Complete and audited, with every test season already seen | Started; too few independent events to judge any model |

Records are not independent events: one game yields many player and horizon records. Every prospective claim states
"n = X games (Y records)". The sample sizes needed to confirm realistic gains are in
[docs/PROSPECTIVE.md](docs/PROSPECTIVE.md).

## Independent auditing

A separate auditor role re-scores every primary result with its own code, tests for leakage by randomising outcomes after a
cut date and rerunning the real pipeline, builds stronger comparators, applies Holm correction, checks pre-registration order
and frozen hashes, and lists defects without editing lab code. **Replicated** means the pre-registered comparison reproduced
under independent scoring, with no leakage, surviving a stronger baseline, on previously seen data. **Validated** is reserved
for prospective evidence. A note on the label: the first (Phase I) audit assigned "Validated" to some experiments for narrow, pre-registered retrospective comparisons
before the stricter holdout protocol existed; the statistics block counts them separately, and no model is prospectively
validated. Defects found include ledger backdating paths, a quantile-scoring weighting error, an MLB suspended-game look-ahead,
and many baseline-strength problems. See [docs/AUDITING.md](docs/AUDITING.md).

## Automated forecasting workflow

Six cycles per day (07:00, 11:00, 15:00, 17:30, 19:00, 22:00 local) run `python -m apex.daily`: each active lab's plugin (labs paused in `ops/focus.json` are skipped) proposes forecasts for events that
have not started; the runner tags the horizon (`T-6h`, `T-24h`, `T-7d`, `early`), records them in the ledger (refusing started
events, first record wins), reconciles final scores and player outcomes from public sources, writes an **anchor** (head hash and
count), then rescores everything and exports the results for the terminal. The scheduler is a macOS LaunchAgent (`ops/schedule.py`); it runs only while the
user is logged in, and a missed slot is lost, not invented. Heavy research jobs share the machine through `apex.resources` (at most two at once, lowered priority). A separate 3-hourly job archives Open-Meteo weather forecasts for upcoming NFL games (`ops/weather_archive.py`), and `ops/daily_report.py` writes the daily NBA research report (see the strategy section).
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/PROSPECTIVE.md](docs/PROSPECTIVE.md).

## Install and usage

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Node.js 22+ for the terminal. On macOS, `brew install libomp` (XGBoost).

```bash
uv sync                                  # Python environment (locked)
uv run pytest                            # tests; those needing raw data skip when it is absent
uv run python examples/quickstart.py     # synthetic data: Elo and Kalman ratings, proper scores, bootstrap CI
uv run python examples/ledger_demo.py    # temporary ledger: hash chain, no backdating, tamper detection

# research commands (need saved predictions / raw data)
uv run python -m apex.scoring            # recompute the leaderboard from saved predictions
uv run python -m apex.prospective        # score ledger forecasts against recorded outcomes
uv run python ops/health.py              # scheduler and data health report
python ops/release/stats.py              # verified statistics for this README

# web terminal
cd web && npm ci && npm test && npm run build && npm start      # http://127.0.0.1:3000
cd web && APEX_DEMO=1 npm run dev                               # synthetic demo data, no private files needed
```

**Raw data is not included.** Sources are public and free; each experiment's `run_command` (in `research/experiments/<ID>.json`)
downloads what it needs through `apex.data.fetch`, which records URL, SHA-256 and licence. Upstream files change, so exact reproduction is only
guaranteed from cached copies. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [DATA_SOURCES.md](DATA_SOURCES.md).

## Repository structure

```
apex/        shared contract: data fetch, experiment save, scoring, metrics, ledger, daily cycle, resources
labs/        research code by sport and method; labs/audit/ holds the independent auditor's code
research/    protocols, hypotheses, experiments/ and audits/ (JSON per experiment), reports, replications, leaderboard
artifacts/   saved predictions, dashboard exports, ledger (append-only)
web/         read-only research terminal (Next.js)
ops/         scheduler, health, release tooling (ops/release/)
examples/    runnable examples and synthetic demo data
docs/        technical documentation (architecture, models, evaluation, prospective, auditing, findings, reproducibility)
tests/       unit and regression tests
```

Generated indexes: `EXPERIMENT_REGISTRY.md`, `MODEL_REGISTRY.md`, `HYPOTHESIS_REGISTRY.md`, `DATA_CATALOG.md`, `AUDIT_REPORTS.md`.

## Data and licensing

Raw data is **not** redistributed here and keeps the terms of its source: some sources are permissive (nflverse and
sportsdataverse CC BY 4.0), some are non-commercial or share-alike (tennis match and charting data, CC BY-NC-SA 4.0; Open-Meteo free tier),
some are "facts only, do not redistribute" (ESPN public JSON, now paused; NBA.com, whose terms also restrict gambling-related use), and Retrosheet requires its notice.
Read [DATA_SOURCES.md](DATA_SOURCES.md) before using or republishing anything derived from them. The repository's own licence has
not been chosen yet; see [docs/LICENSE_DECISION.md](docs/LICENSE_DECISION.md). Until a licence file is added, all rights are reserved.

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at 20 Sunset Rd., Newark, DE 19711.

## Known limitations

- **No clean holdout.** Every retrospective test season was seen before, so verdicts cap at Replicated; only the ledger can do more.
- **The ledger is tiny.** Prospective samples are a handful of independent games on very few dates; nothing can be rated.
- **No version control during the research.** Pre-registration order rests on file modification times; anchors are only protective if stored externally.
- **Win-probability effects are small** and unconfirmable within a season; player and quantile targets are more testable.
- **Information horizon mismatches** (for example NBA player forecasts trained on the report one hour before tip and used earlier) and a carried-forward NFL starting-quarterback field.
- **Auditor independence is of process and code, not of model family.** The auditor is also an AI agent; humans set direction and reviewed outcomes but did not re-derive the statistics.
- **Platform**: scheduler and file protection target macOS; the ledger needs POSIX locks; Windows is unsupported. The scheduler runs only while a machine is awake and logged in.
- **Data terms** limit redistribution and commercial use; some upstream sources are undocumented APIs that can change.
- **Not done**: independent audit of the Phase IV MLB and tennis work, an MLB prospective plugin, NCAAM player research (paused). Done in Phase IV and audited: the NBA additive quantile/GAM comparison and NFL copula dependence.
- **Data dependency**: NBA forecasting needs a results source that is not yet cleared and authorised (the data gate above); until then forecasts are made on stale features and flagged as such.
- **Repository state**: some documents (for example `LAB_STATE.md`) are working notes and may lag the generated statistics; trust the statistics block and the audit JSON files.

## Research roadmap

1. **Let the ledger accumulate; judge only at pre-specified sample sizes.** No model is rated before it has the independent events its power calculation requires.
2. **Close the NBA data gate by 2027-01-15** (a cleared, authorised source of final scores and player box scores) or move the primary focus to the NFL; keep running the NBA participation shadow model beside its incumbent, with fallback and horizon-matched pairing.
3. **NBA research queue** ([docs/NBA_ARCHITECTURE.md](docs/NBA_ARCHITECTURE.md)): horizon-conditioned participation, minutes given teammate absences, unlisted-player participation, calibration monitoring; gates are prospective game counts, and no claim is made before them.
4. **Build future models against absence-aware, equal-effort baselines** and favour targets with larger effect-to-noise ratios (participation, minutes, workload, quantiles).
5. **Close the audit defect list and the data-terms review.** Expansion to another sport only after the NBA has reliable pipelines and enough prospective evidence; paused work (tennis, NCAAM) is preserved, not abandoned.

## AI-assisted development

APEX was built by Claude Code agents (Anthropic) working under the direction of a human founder. The humans set the mission,
the hard limits (no wagering, no spending, no circumvention of access controls), the research protocol and the decisions that
mattered; the agents wrote the code, ran the experiments, wrote the reports, and, in a separate role, audited the work. The
audit is a process check by an independent agent, not a substitute for peer review by statisticians. Every claim in this
repository should be checked against the files it cites; where the code and a report disagree, trust the code.

## Disclaimer

**Research only. This is not betting advice and not a product.** Nothing here recommends or enables wagering, sizing stakes or
trading on forecasts, and no result is a claim of profitability. Forecasts carry no guarantee of accuracy; the models are
mostly of unproven value out of sample. Use at your own risk.

## Documentation

[STRATEGY](docs/STRATEGY.md) · [NBA_ARCHITECTURE](docs/NBA_ARCHITECTURE.md) · [ARCHITECTURE](docs/ARCHITECTURE.md) · [MODELS](docs/MODELS.md) · [EVALUATION](docs/EVALUATION.md) · [PROSPECTIVE](docs/PROSPECTIVE.md) ·
[AUDITING](docs/AUDITING.md) · [FINDINGS](docs/FINDINGS.md) · [REPRODUCIBILITY](docs/REPRODUCIBILITY.md) · [LICENSE_DECISION](docs/LICENSE_DECISION.md) ·
[CONTRIBUTING](CONTRIBUTING.md) · [SECURITY](SECURITY.md) · [CODE_OF_CONDUCT](CODE_OF_CONDUCT.md) · [Research charter](RESEARCH_CHARTER.md) · [Protocol](research/PROTOCOL.md)
