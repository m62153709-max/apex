# Examples

Minimal, runnable examples. They need only this repository and `uv sync`; no raw data, no network, no private files.

| File | What it shows | Runtime |
|---|---|---|
| `quickstart.py` | Synthetic league: an Elo rating and a Kalman (local-level) rating, strictly chronological forecasting, proper scores from `apex.metrics` (log loss, Brier, ECE) and a paired, date-clustered bootstrap confidence interval. | about 5 s |
| `ledger_demo.py` | The forecast ledger API in a temporary directory: hash chain, ledger-assigned timestamps, first-record-wins, refusal of started events, outcomes in a separate file, anchors, and detection of edited, deleted and truncated records. | about 4 s |

```bash
uv sync
uv run python examples/quickstart.py
uv run python examples/ledger_demo.py
```

`ledger_demo.py` redirects `apex.ledger.FORECASTS` and `apex.ledger.OUTCOMES` to a temporary directory for its own process only.
It never writes to `artifacts/ledger/`. The synthetic world in `quickstart.py` says nothing about real sports.

`demo_data/` (a small sample dataset for the web terminal, maintained separately) is described in its own README.

Tested by `tests/test_examples.py`.
