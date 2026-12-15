## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## Kind of change

- [ ] Bug fix or documentation
- [ ] Tooling, CI or web terminal
- [ ] Research code or a new experiment (also complete the section below)

## Checklist

- [ ] `uv run pytest -q` passes (and `cd web && npm test` if the web terminal changed)
- [ ] No raw data, credentials, personal paths or files from `artifacts/ledger/` are included
- [ ] No wagering, betting-advice or odds-tipping features (these are out of scope and will not be merged)
- [ ] Numbers in docs or the README come from files or `python ops/release/stats.py`, not from memory

## For research changes

- [ ] The comparison was pre-registered before test metrics were computed (`research/PROTOCOL.md`)
- [ ] The baseline is tuned as hard as the challenger and uses the same information
- [ ] Negative and inconclusive results are saved, not dropped
- [ ] I did not set a status of Replicated or Validated (only the independent auditor does)
