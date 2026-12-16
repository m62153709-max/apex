# Reproducibility

What is pinned, what is not, how to acquire the data, and how to rerun things. Short version: **the code and the saved
research record are in the repository; the raw data is not**, and byte-exact reproduction of old results is only guaranteed
from the cached copies on the machine that produced them.

## 1. What is versioned

| Item | Mechanism |
|---|---|
| Python dependencies | `pyproject.toml` (Python 3.12 or newer) and the lockfile `uv.lock`. Use `uv sync --frozen` for exactly the locked versions. |
| Web dependencies | `web/package-lock.json`; `npm ci`. |
| Seeds | One global `apex.SEED = 20261213` used by bootstraps and stochastic procedures. |
| Raw data | `data/manifests/<sport>.jsonl`: one line per download with URL, relative path, source, licence, bytes, **SHA-256**, and fetch time. Manifest files are append-only (macOS `uappnd`), and the first line for a path is its baseline. |
| Dataset pins | `data/manifests/versions/phase1-end.json` and `phase2-end.json`: path to SHA-256 snapshots; `python -m apex.integrity` verifies raw files against manifests and pins. |
| Raw files | Immutable once written (macOS `uchg`); a refreshed source is fetched under a **new dated name** by `apex.data.fetch`, never overwritten. |
| Experiments | `research/experiments/<ID>.json` stores the `run_command`, split sizes and periods, `n_variants_tried`, `selection_data`, `weaknesses`; predictions are saved in `artifacts/predictions/<ID>.parquet`. Metrics are recomputed by `apex.scoring`. |
| Model specifications | `apex.freeze` writes SHA-256 hashes of code, configuration and manifest lines and a single spec hash (git-independent). |
| Forecasts | The hash-chained ledger and anchors (PROSPECTIVE.md). |
| Registries | `EXPERIMENT_REGISTRY.md`, `MODEL_REGISTRY.md`, `HYPOTHESIS_REGISTRY.md`, `DATA_CATALOG.md` are generated (`python -m apex.registry`); do not edit by hand. |
| Audit record | `research/audits/*.json` and `*.md` with the checks the auditor ran. |

**No version control during the research.** The experiments ran in a working directory without git, so the order of pre-registration
and test scoring was checked from file modification times, which is weaker than commit history. The public repository's history
starts at release; it does not retroactively prove ordering. The audits state this limit in every ordering check. Anchors
and spec hashes were designed to give some of that assurance without git, but anchors only protect if stored externally.

## 2. Acquiring the data

The repository contains no raw data. All sources are free and public and are downloaded without logging in, through
`apex.data.fetch`, which caches, logs provenance and records the licence. The authoritative list of sources, licences and
terms of use is `DATA_SOURCES.md` (maintained by release engineering) with `DATA_CATALOG.md` as the generated inventory.

**Licence and terms matter.** Several sources are non-commercial or "facts only, do not redistribute" (tennis data under
CC BY-NC-SA 4.0; NBA.com terms bar gambling use; ESPN's JSON API is undocumented and its terms apply; Retrosheet requires a
notice; Open-Meteo's free tier is non-commercial). Download only what you may, respect robots.txt and rate limits, and do not republish
raw files. See `DATA_SOURCES.md` and [LICENSE_DECISION.md](LICENSE_DECISION.md).

Typical acquisition, by sport. Each module logs every file in `data/manifests/` and skips files that already exist:

```bash
uv sync --frozen
uv run python -m labs.basketball.acquire          # sportsdataverse-data releases (NBA, NCAAM box scores, schedules)
uv run python -m labs.baseball.download           # Retrosheet, Chadwick register, MLB Stats API, Open-Meteo
uv run python -m labs.tennis.download             # tennis match files and Match Charting Project (non-commercial)
uv run python -m labs.intelligence.data           # pre-game information archive sources
python -m apex.integrity                          # verify raw files against manifests
```

Football (nflverse) and the Phase II and III additions are fetched by the first stage of each experiment's `run_command`
(`apex.data.fetch` is called from the feature code). Some data cannot be reconstructed: the pre-game archive (injury reports,
lineups, depth charts, weather forecasts) is only valid as a timestamped snapshot collected at the time, and past ESPN
scoreboard snapshots were not saved by the source.

**Source policy and paused sources.** ESPN automated extraction is paused (`ops/source_policy.json`, enforced in `apex.data.fetch`), and the
public repository ships no ESPN data, so a clone cannot collect it. Commands that would contact a paused host stop with `SourcePaused`; this is
a policy state, not a bug. To configure the policy, edit `paused_hosts` in `ops/source_policy.json` (a JSON object mapping host to reason; subdomains
match). Only remove a host if you have read that source's terms and are permitted to collect from it. Experiments that need ESPN-derived data
reproduce only from cached or user-supplied copies; see [DATA_SOURCES.md](../DATA_SOURCES.md) for cleared and ambiguous replacements.

## 3. Rerunning

```bash
uv sync --frozen
uv run pytest -q                                  # unit and regression tests; those needing raw data skip or fail without it
uv run python examples/quickstart.py              # synthetic, no data needed
uv run python examples/ledger_demo.py             # temporary ledger, no data needed
uv run python -m apex.scoring                     # recompute every metric and the leaderboard from saved predictions
python ops/release/stats.py                       # verified statistics block for the README
```

To rerun an experiment, use the `run_command` in `research/experiments/<ID>.json` (every one has the form
`uv run python -m labs.<lab>...`). For example `uv run python -m labs.mathematics.phase3.exp_dynamic wta` recreates MATH-E30.
Long jobs should go through the resource manager (`uv run python -m apex.resources run -- <command>`). Rerunning an
experiment overwrites its saved predictions; do that in a scratch copy of the repository if you want to compare (the auditor does).

`python -m apex.scoring` needs `artifacts/predictions/`, which is large and may be omitted from the public repository; the
leaderboard export `artifacts/export/leaderboard.json` carries the scored results.

## 4. Determinism caveats

- **Upstream data changes.** nflverse, sportsdataverse and ESPN revise historical files, and ESPN scoreboard snapshots reflect the day they were taken.
  Re-downloading can produce different bytes; the manifests record what was used, not what a source serves today.
  Predictions reproduced exactly (max absolute difference 0) when the auditor reran experiments from the cached raw files, but that is the same
  machine's data.
- **Hardware and library versions.** Not tested across machines. BLAS and OpenMP reduction order, XGBoost multi-threading and
  Apple Silicon versus x86 can change low-order digits. Thread counts are capped at 2 by default, which makes results more repeatable but not bitwise portable.
- **Hash-seed dependence.** NFL-E11's `roster_ol` and `roster_both` variants were not reproducible because of a tie-break that depended on Python's hash seed; set `PYTHONHASHSEED=0` when reproducing such code. Phase III code was written to avoid this, but not every module was rerun.
- **Optimisers.** Type-II ML and random-search tuning are seeded, but multi-start fits can land in different local optima if the code changes; the two-start fit in MATH-E26 was added after a first-start failure and the earlier run was not logged.
- **Stochastic simulation.** Monte Carlo experiments (NFL workload, NegBin and Markov simulators) are seeded; changing the number of draws changes results by Monte Carlo error.
- **Clocks.** The scheduled cycle, the ledger's `generated_at` and horizons depend on the machine clock and time zone. The
  ledger is not reproducible by rerunning: forecasts are a record of what happened at the time.
- **Platform.** The scheduler (`launchctl`), file protection (`chflags`) and the ledger's file locks (`fcntl`) target macOS and
  Linux; Windows is untested and unsupported. xgboost needs `libomp` on macOS (`brew install libomp`).
- **Runtime.** A full rerun of everything is long (multi-hour fits, a 1.5 min per season NFL simulation, hundreds of thousands of rows) and
  was done on a shared 8 core, 16 GB machine; use the resource manager.
- **Not rerun by the auditor.** Each audit report lists what was not rerun end to end (for example the PRA copula experiment, the 10-replicate
  simulation, multi-hour dynamic fits). Treat those as "reproduced from saved predictions", not "reproduced from raw".

## 5. Verifying the integrity of what is in the repository

```bash
uv run python -m apex.integrity         # raw files vs manifests (needs data/)
uv run python -c "from apex import ledger; print(ledger.verify(), 'ledger records verified')"   # needs artifacts/ledger/
cd web && npm test                      # includes a check that the TypeScript ledger verifier agrees with the Python writer
python ops/release/stats.py --check     # README statistics match the files
```

## 6. What a third party can and cannot reproduce

| Can | Cannot |
|---|---|
| Run all tests that do not need raw data; the examples; the web terminal on the synthetic demo data (`APEX_DEMO=1`) | Rebuild the raw data bit for bit |
| Recompute every metric from saved predictions (if provided) and compare with the audit reports | Verify the order of pre-registration and test scoring beyond file times |
| Download current public data and rerun an experiment end to end (results will differ slightly where sources changed) | Reproduce the live prospective ledger, or the timestamped pre-game archive |
| Verify the ledger hash chain | Confirm that anchors were not rewritten, unless they are in an external history |
