# Contributing to APEX

APEX is a research project, so the bar for a contribution is evidence, not enthusiasm. Bug reports, test improvements,
documentation fixes, replication attempts and methodological criticism are all welcome.

## Scope

In scope: probabilistic forecasting methods, evaluation methodology, auditing and leakage tests, reproducibility,
documentation, the web terminal and tooling.

Out of scope, and not accepted in any form: wagering features, betting advice or tips, bankroll or stake sizing, odds
shopping, automated betting, and anything that circumvents authentication, paywalls, CAPTCHAs, rate limits or a site's terms.
Market prices may appear only as an external benchmark, never as a recommendation. See [SECURITY.md](SECURITY.md).

## Getting set up

```bash
uv sync                      # Python 3.12; on macOS also: brew install libomp (xgboost)
uv run pytest -q             # tests that need raw data skip themselves when it is absent
uv run python examples/quickstart.py
cd web && npm ci && npm test && npm run build
```

Raw data is not in the repository; see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and `DATA_SOURCES.md`.
Most contributions do not need it.

## The research rules (short version)

The full protocol is in `research/PROTOCOL.md`, `research/PROTOCOL_PHASE2.md`, `research/PROTOCOL_PHASE3.md` and
`research/PROTOCOL_HOLDOUT.md`. They bind every experiment:

1. **Chronological evaluation only.** Train, then validation, then test. Select on validation. No shuffled splits.
2. **Pre-register before you look at test metrics.** Write the splits, baseline, primary model, metric and minimum
   meaningful effect in `research/reports/<name>_prereg.md` first. Record `n_variants_tried`.
3. **Every feature must be knowable before the event.** Orientation of binary targets must not encode the outcome.
4. **The baseline gets the same effort and the same information as the challenger.** Tune it on the same validation
   data. A grid edge is a defect. This rule exists because Phase II baselines that ignored teammate absences exaggerated
   gains two to three times.
5. **Metrics are never supplied by the experiment author.** Save predictions with `apex.experiment.save`; `apex.scoring`
   computes every metric from them. Do not hand-type results.
6. **Negative results are results.** Save them as Rejected or Inconclusive.
7. **Only the independent auditor marks an experiment Replicated or Validated.** Authors may set Preliminary,
   Inconclusive or Rejected.
8. **Never edit `artifacts/ledger/`.** The prospective ledger is append-only and hash-chained; only the scheduled cycle
   (`apex.daily`) writes it.
9. **Downloads go through `apex.data.fetch`** so provenance (URL, SHA-256, licence) is recorded.

## Pull requests

- Keep a PR to one idea. Describe what changed and why; link an issue where one exists.
- Run `uv run pytest -q`; run `cd web && npm test` if you touched the terminal.
- Statistics quoted in the README come from `python ops/release/stats.py`; run `--write-readme` if they changed.
- Tests that need private data must skip cleanly when it is absent (`pytest.mark.skipif` on the data path).
- New numerical code needs a test that would fail if it leaked the future: perturb outcomes after a cut date and assert
  that earlier outputs are unchanged (see `tests/test_audit_defects.py` and `labs/football/phase3/workload/leak.py`).
- No secrets, tokens, personal paths or raw third-party data in commits.

## Code and docs style

Plain, direct and verified. State what was measured, with the sample size and interval. Do not write "validated" for
anything that has not been prospectively validated and audited; do not claim profitability or edge. Where the code and a
report disagree, trust the code and fix the report.

## Conduct

Be courteous and assume good faith; see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Licence

The repository has no licence file yet; see [docs/LICENSE_DECISION.md](docs/LICENSE_DECISION.md). Until the maintainer
chooses one, do not assume any grant beyond viewing. Contributions will be accepted under whatever licence is chosen.
