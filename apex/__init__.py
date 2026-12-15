"""APEX shared research contract. All experiments are scored and logged through this package."""
import os
from pathlib import Path

# Resource-aware defaults: cap BLAS/OpenMP thread pools before numpy/xgboost load, so several research jobs can
# share one machine without oversubscribing cores. Override by setting the variables before importing apex.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"
EXPERIMENTS = ROOT / "research" / "experiments"
AUDITS = ROOT / "research" / "audits"
PREDICTIONS = ROOT / "artifacts" / "predictions"
EXPORT = ROOT / "artifacts" / "export"
LEDGER = ROOT / "artifacts" / "ledger"
SEED = 20261213
