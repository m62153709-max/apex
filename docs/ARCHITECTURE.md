# Architecture

This document describes how APEX is put together as software: the shared contract in `apex/`, the research labs in
`labs/`, the scheduler that records forecasts, the plugin contract, resource management, and the web terminal. For the
mathematics see [MODELS.md](MODELS.md); for evaluation see [EVALUATION.md](EVALUATION.md).

Everything below is derived from the code. Paths are relative to the repository root.

## 1. Layers

```mermaid
flowchart TB
    subgraph SRC["Public sources (free, no login)"]
        S1["nflverse / sportsdataverse"]
        S2["Retrosheet / Chadwick / MLB Stats API"]
        S3["Tennis Abstract data (Sackmann)"]
        S4["ESPN public JSON / NBA injury PDFs"]
        S5["Open-Meteo weather"]
    end
    subgraph CORE["apex/  (shared contract)"]
        D["data.fetch\ncache + SHA-256 manifest"]
        E["experiment.save\npredictions + metadata"]
        SC["scoring + metrics\nproper scores, bootstrap"]
        L["ledger\nhash-chained, append-only"]
        DL["daily\n6-cycle runner"]
        RC["reconcile + prospective\noutcomes and scoring"]
        RS["resources\nheavy-job slots"]
    end
    subgraph LABS["labs/<lab>/"]
        LB["research code\nphase1 / phase2 / phase3"]
        PL["prospective.py\nplugin"]
    end
    subgraph OUT["Outputs"]
        P["artifacts/predictions/*.parquet"]
        X["artifacts/export/*.json"]
        R["research/ experiments, audits, reports"]
        LG["artifacts/ledger/*.jsonl"]
    end
    W["web/ terminal\n(Next.js, read-only)"]
    SRC --> D --> LB
    LB --> E --> P --> SC --> X
    SC --> R
    PL --> DL --> L --> RC --> X
    RC --> LG
    X --> W
    R --> W
    LG --> W
    RS -. throttles .-> LB
```

| Layer | Path | Role |
|---|---|---|
| Shared contract | `apex/` | The only code every lab must use: data fetch, experiment save, scoring, ledger. Labs may not edit it; bugs are reported to the director. |
| Research labs | `labs/basketball`, `football`, `baseball`, `tennis`, `intelligence`, `mathematics`, `replication` | Sport and method research. Each phase lives in its own subfolder (`phase2/`, `phase3/<workstream>/`) so audited `run_command`s stay reproducible. |
| Audit | `labs/audit/` | The independent auditor's own re-implementations, leakage tests and verdict scripts. Written without importing lab feature code. |
| Research record | `research/` | Protocols, hypotheses, experiment metadata (`experiments/<ID>.json`), audit verdicts (`audits/<ID>.json`), pre-registrations and reports. |
| Artifacts | `artifacts/` | Saved predictions, dashboard exports, and the forecast ledger. |
| Operations | `ops/` | macOS LaunchAgent installer (`schedule.py`), scheduler health (`health.py`), release tooling (`release/`). |
| Terminal | `web/` | Next.js application that reads the files above at request time and writes nothing. |

## 2. The shared contract (`apex/`)

| Module | Responsibility |
|---|---|
| `__init__.py` | Paths (`ROOT`, `RAW`, `LEDGER`, ...), the global `SEED`, and defaults that cap BLAS/OpenMP threads at 2 so several jobs can share a machine. |
| `data.py` | `fetch(url, rel, sport, source, license)` downloads once, never re-downloads, writes a manifest line (URL, SHA-256, bytes, fetch time, licence) to `data/manifests/<sport>.jsonl`, and marks the file immutable (macOS `chflags uchg`). To refresh a source, fetch under a new dated name. |
| `integrity.py` | Verifies raw files against manifests; pins dataset versions (`data/manifests/versions/`). |
| `experiment.py` | `save(meta, predictions)` validates the experiment contract and writes `artifacts/predictions/<ID>.parquet` and `research/experiments/<ID>.json`. Authors can only set `Proposed`, `Data unavailable`, `In development`, `Preliminary`, `Inconclusive`, `Rejected`. |
| `metrics.py` | Proper scoring rules, calibration, the date-clustered paired bootstrap (see EVALUATION.md). |
| `scoring.py` | Recomputes every metric from saved predictions and writes `artifacts/export/leaderboard.json` and `research/LEADERBOARD.md`. Experiment authors do not supply metrics. |
| `freeze.py` | Git-independent specification freezing: SHA-256 of each file and one spec hash. |
| `ledger.py` | The prospective forecast ledger (see PROSPECTIVE.md). |
| `daily.py` | The automated forecasting cycle and plugin runner. |
| `reconcile.py` | Attaches final scores to elapsed game forecasts. |
| `prospective.py`, `prospective_models.py` | Score recorded forecasts; account for independent events per `model_version`. |
| `registry.py`, `sync_audit.py` | Generate the `*_REGISTRY.md` indexes and stamp audit verdicts onto sport exports. |
| `resources.py` | Resource-aware execution of heavy jobs (section 5). |

### Experiment contract

An experiment saves per-event predictions with columns `event_id`, `event_time`, `season`, `split` (`val` or `test`), `y`,
and one prediction column per model with a prefix by task:

| Task | Column | Content |
|---|---|---|
| binary | `p__<model>` | P(y = 1), orientation fixed by a rule that cannot encode the outcome |
| continuous | `mu__<model>`, optional `sigma__<model>` | Gaussian predictive mean and standard deviation |
| count | `pmf__<model>` | probabilities over 0..K-1, top bin = tail |
| quantile | `q__<model>` | quantiles at the levels in `meta["quantile_levels"]` |

`save` rejects non-finite values, duplicate `event_id`s, pmfs that do not sum to one, non-monotone quantiles, a constant
binary `y` (a sign of an orientation leak), and statuses an author may not set. The metadata must name a `baseline` and a
`primary` model, the dataset split sizes and periods, `hypothesis_ids`, `weaknesses` and a `run_command`.

`scoring.score` then compares every model to the baseline on each split, with date-clustered and week-clustered bootstrap
intervals, per-season breakdowns and calibration. The loss is log loss (binary), Gaussian CRPS if the baseline has a
sigma (otherwise MAE), and discrete or quantile CRPS for count and quantile tasks. It never compares MAE against CRPS.

## 3. The research organisation

Research is run by Claude Code agents with fixed roles (`.claude/agents/`), under direction set by the human founder.

```mermaid
flowchart LR
    F["Human founder\nsets mission and limits"] --> D["Research director\n(lead agent)"]
    D --> A1["apex-basketball"]
    D --> A2["apex-football"]
    D --> A3["apex-baseball"]
    D --> A4["apex-tennis"]
    D --> A5["apex-intelligence"]
    D --> A6["apex-mathematics"]
    D --> A7["apex-replication"]
    D --> A8["apex-literature"]
    D --> A9["apex-product\n(terminal)"]
    A1 & A2 & A3 & A4 & A5 & A6 & A7 --> PR["pre-registration\nthen frozen test run\n(apex.experiment.save)"]
    PR --> AU["apex-auditor\nindependent: re-scores, leak tests,\nstronger baselines, verdict JSON"]
    AU -->|"Replicated / Inconclusive / Rejected"| LED["Research record"]
    D -->|"plugin proposal after audit"| PLG["labs/*/prospective.py"]
    PLG --> CYC["apex.daily cycle"]
```

Rules enforced by protocol, not by the model of any one agent: a lab writes only inside its own folder; nobody edits `apex/`
or the ledger; the auditor never audits its own models and may reject any finding; only the auditor sets `Replicated` or
`Validated`; nothing enters a prospective plugin until it has been audited and the director agrees. See
[AUDITING.md](AUDITING.md).

## 4. Automated forecasting: the scheduler

`ops/schedule.py` installs a macOS LaunchAgent (`local.apex.daily`) that runs `python -m apex.daily` at **07:00, 11:00,
15:00, 17:30, 19:00 and 22:00 local time** (six cycles a day). It runs only while the user is logged in. After sleep,
launchd runs one catch-up cycle on wake; if the machine is off or logged out, that slot is lost and nothing is invented.
The longest gap between slots is nine hours (22:00 to 07:00), which `ops/health.py` uses as its staleness threshold.

```mermaid
sequenceDiagram
    participant LA as LaunchAgent (6 slots/day)
    participant DL as apex.daily
    participant PL as labs/*/prospective.py (child process)
    participant LG as ledger
    participant RC as reconcile
    LA->>DL: python -m apex.daily
    DL->>DL: take file lock (second cycle exits), ledger.verify()
    loop each lab plugin (45 min timeout, own process)
        DL->>PL: forecasts()
        PL-->>DL: ledger-ready records for events not yet started
        DL->>DL: tag horizon (T-6h, T-24h, T-7d, early)
        DL->>LG: record_many(...)  (refuses started events)
    end
    DL->>RC: reconcile.main() (fetch scores, record game outcomes)
    loop each lab with due player records
        DL->>PL: outcomes(pending)
        PL-->>DL: (event_id, outcome, source)
        DL->>LG: record_outcomes(...)
    end
    DL->>LG: anchor()
    DL->>DL: prospective.main() -> exports, ops.json
```

Notes taken from the code:

- A plugin's failure is caught per lab and stored in `artifacts/export/ops.json`; other labs still run. Offline, plugins
  fail for that cycle.
- The horizon tag is computed from hours to start: at most 6 h is `T-6h`, at most 24 h `T-24h`, at most 168 h `T-7d`,
  otherwise `early`. The ledger key is `(event_id, model_version, horizon)`, so each horizon is a separate vintage.
- Plugins never write the ledger; the runner does. A game that has started is never forecast (`ledger._check` refuses it).
- `ops/health.py` reads the scheduler state, `artifacts/daily.log`, `ops.json` and manifests, and writes
  `artifacts/export/health.json` without running a cycle or touching the ledger.
- The scheduler is macOS-specific (`launchctl`, `chflags`). The ledger uses POSIX `fcntl` locks, so it needs macOS or
  Linux; Windows is not supported.

## 5. The plugin contract

A lab becomes part of the cycle by providing `labs/<lab>/prospective.py` (documented in the `apex/daily.py` docstring and
`research/PROTOCOL_PHASE2.md`):

```python
def forecasts() -> list[dict]
    # ledger-ready records for events that have not started (within about 7 days)
def outcomes(pending: list[dict]) -> list[tuple[event_id, outcome_dict, source]]   # optional
    # for elapsed player-level records of this lab
```

Each record carries the ledger's required keys: `event_id`, `sport`, `event_start`, `description`, `model_version`,
`experiment_id`, `information_cutoff`, `distribution`, `assumptions`, `missing_information`, `limitations`, `factors`,
`data_completeness`, plus `kind` (`game` or `player`) and `lab`. Conventions:

- A game distribution is `{p_home, margin_mean, margin_sd, margin_q05, margin_q95, total_mean, total_sd}`. A player
  distribution is `{p_play, <stat>: {mean, q05, q10, q25, q50, q75, q90, q95}, ...}` and states whether it is conditional
  on playing.
- `model_version` must differ from earlier versions and change whenever the model changes. The audit status of the
  supporting experiment is read at forecast time and written into the record, because ledger text is permanent.
- Plugins refresh inputs through `apex.data.fetch` under new dated names, must finish in under 15 minutes, and cache fitted
  work. The ledger is kept compact (about 200 player records per sport per day).
- Plugins run in a child process (`python -m apex.daily --child <lab> <forecasts|outcomes> ...`), so a crash or a timeout
  cannot corrupt the runner.
- Shadow candidates (for example `nba-v3.0-pplay-shadow`, `ncaam-v3.0-kf`) are recorded beside, never in place of, the
  model they might replace, and carry their audit status and fallback flags.

The intelligence lab's plugin is an archive only: its `forecasts()` snapshots public pre-game information and returns an
empty list.

### Strategic focus (`ops/focus.json`)

`ops/focus.json` holds the strategic focus decided on 2026-12-16: primary sport (NBA), fallback (NFL), a data gate with a deadline (2027-01-15), `paused_labs` and `passive_labs`. `apex.daily.plugins()` returns the lab plugins that are not paused; paused labs keep their code, data, research and ledger history. The rationale is in [STRATEGY.md](STRATEGY.md); the NBA component design is in [NBA_ARCHITECTURE.md](NBA_ARCHITECTURE.md).

### NBA live layer

With ESPN paused, the basketball plugin's `forecasts()` and `outcomes()` delegate to `labs/basketball/prospective_live.py` (the earlier ESPN bodies are kept for rollback). `labs/basketball/phase4/live.py` builds the same frames as the audited Phase II data code without ESPN calls: the cached release schedule, the archived expected-lineups files, the official injury-report PDFs, and at most three requests per run to a free partial score source (not fed into the models). It annotates every record with a data-staleness statement, logs coverage, and refuses to forecast once results are more than 10 days old. `outcomes()` returns nothing unless a licensed box-score source is configured, so player outcomes stay pending. The model code is imported unchanged, so model versions (`nba-v2.1`, `nba-v3.0-pplay-shadow`) and ledger keys are unchanged. The independent auditor approved the wiring (not any model) with conditions (`research/audits/AUDIT_PHASE4_NBA_LIVE.md`).

### Daily NBA research report

`ops/daily_report.py` reads the ledger, the exported prospective and health files and the audit records, applies conservative selection gates, and writes `artifacts/export/daily_report.json` and `research/daily/YYYY-MM-DD.md`; the dashboard page `/daily` renders it. It never writes the ledger and never runs the cycle. See [PROSPECTIVE.md](PROSPECTIVE.md) section 10.

### Weather archive

`ops/weather_archive.py` (LaunchAgent `local.apex.weather`, every three hours) archives Open-Meteo weather *forecasts* for upcoming NFL games at fixed lead times, so the forecast available before kick-off can later be tested rather than the observed weather. It makes no requests when no game is inside a lead-time window.

### Source policy and paused sources

`apex.data.fetch` checks every URL against `ops/source_policy.json` before any request. Hosts under `paused_hosts` (currently `espn.com` and `espncdn.com`) raise `SourcePaused`; cached files stay readable, and `apex.daily` marks the affected plugin `paused` instead of failing. This is why ESPN-dependent plugins (NBA, NCAAM and tennis scoreboards and reconciliation) do nothing until replaced by cleared sources; ESPN-free collectors live under `labs/*/phase4/sources/`. See [DATA_SOURCES.md](../DATA_SOURCES.md).

## 6. Resource management (`apex.resources`)

Research jobs share one machine (the project was developed on 8 cores and 16 GB, with about nine agents at once).
`apex/resources.py` keeps heavy jobs from starving the scheduled cycle:

```bash
uv run python -m apex.resources status
uv run python -m apex.resources run [--slots N] [--name NAME] -- <command ...>
```

- `heavy_slot` takes one of at most two (`MAX_HEAVY = 2`) kernel-held `flock` locks in `artifacts/.slots/`. A job waits for
  a free slot; slots are released automatically when the job exits or its holder dies.
- `run` lowers the process priority (`nice 10`) so the forecasting cycle keeps priority, and sets
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to 2 if unset.
- `status` reports cores, one-minute load, free disk space, slot occupancy and thread caps.
- Lightweight work (documentation, audits that only rescore saved predictions) needs no slot.
- The Phase IV audits ran their heavy refits this way, with a job name (for example `audit-nfl4`, `audit-nba4`) and one worker thread.

## 7. The web terminal (`web/`)

Next.js 16 and React 19 with TypeScript, IBM Plex fonts, `react-markdown`. Pages (`web/app/`): Command Center, Upcoming,
Players (distributions), Sports, Models and Compare, Prospective performance, Forecasts (ledger), Intelligence, Archive,
Operations and Simulate. `web/lib/data.ts` reads `artifacts/`, `research/` and the registries from disk and tolerates
missing or half-written files. It never writes. With `APEX_DEMO=1` it reads the synthetic data in `examples/demo_data/`
instead and freezes its clock at the demo's reference time; synthetic data is labelled with a banner and never mixed
with real data. `web/lib/ledger.ts` re-implements ledger verification in TypeScript; a test checks that a chain written by
the Python code verifies there, including awkward floats and non-ASCII text. `npm start` binds to `127.0.0.1`.

## 8. Reproducibility mechanisms in the architecture

- Raw data is immutable and manifested (SHA-256, licence, fetch time); pinned versions detect silent change.
- Experiments name a `run_command`; the auditor reruns it in an isolated copy and compares predictions byte for byte where
  feasible.
- Specifications can be frozen with `apex.freeze`, independent of git.
- A single global `SEED` (`20261213`) drives bootstraps and stochastic procedures.

Details and caveats are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
