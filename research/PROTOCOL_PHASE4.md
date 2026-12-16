# Phase IV protocol (targeted research; supplements PROTOCOL.md, PROTOCOL_PHASE3.md, PROTOCOL_HOLDOUT.md)

Goal: accuracy, credibility, reproducibility, not volume. A direction that fails is documented and closed.

1. Work lives in `labs/<lab>/phase4/<workstream>/` with a `STATE.md` (what is done, exact commands to resume, intermediate files). Every long job is
   resumable: write checkpoints/intermediates under `data/processed/<lab>_p4/`, skip finished units on rerun.
2. Heavy jobs (more than ~1 CPU-minute or >1 GB RAM) run only through the limiter:
   `uv run python -m apex.resources run --name <workstream> -- <command>` (max 2 heavy jobs machine-wide, nice 10, BLAS threads capped).
   Never use n_jobs>1; never start background processes that outlive your task; no polling loops with `pgrep -f` on your own pattern.
3. Strong interpretable baselines first, tuned with the SAME information as the challenger (incl. teammate absences, opponent, rest). Report
   challengers against the strongest baseline, not the weakest.
4. Pre-registration file before any test-period metric; freeze (`apex.freeze`) code+config; ONE test evaluation; Holm over the registered family;
   `n_variants_tried` counts everything tried. Prefer genuinely untouched data (see `research/reports/holdout_inventory.md`), and label any seen-season
   evidence as such: nothing on seen seasons can be called Validated.
5. Save experiments with `apex.experiment.save` (author statuses only). Negative and inconclusive results are saved and reported.
6. Information quality is a first-class variable: ablate each information source (availability status, snapshot timing, minutes, role, teammates, opponent, weather)
   and report its marginal value separately from model class.
7. No new model enters `labs/*/prospective.py` or the ledger before independent audit. Do not edit `artifacts/ledger/`, run `apex.daily`, delete data, or touch paid services.
   ESPN hosts are paused by `ops/source_policy.json`; do not fetch them and do not work around it.
