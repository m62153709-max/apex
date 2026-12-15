"""Experiment contract.

An experiment saves (1) per-event predictions and (2) a metadata record. Metrics are NOT supplied by the
experiment author: apex.scoring recomputes them from the prediction file.

predictions columns: event_id(str), event_time(date/datetime), season(int), split('val'|'test'), y(float)
  binary task:      p__<model>
  continuous task:  mu__<model>  and optionally sigma__<model> (Gaussian predictive sd)
  count task:       pmf__<model>  list of probabilities over 0..K-1 (same K for all rows of a model; top bin = tail)
  quantile task:    q__<model>    list of quantiles at meta["quantile_levels"] (include .025 .1 .25 .5 .75 .9 .975)
Optional: group__<name> columns for subgroup stability.
"""
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from . import EXPERIMENTS, PREDICTIONS, ROOT

REQUIRED = ["id", "agent", "sport", "title", "hypothesis_ids", "task", "dataset", "models", "baseline",
            "primary", "status", "interpretation", "weaknesses", "next_action", "run_command"]
PREFIX = {"binary": "p__", "continuous": "mu__", "count": "pmf__", "quantile": "q__"}
AUTHOR_STATUSES = {"Proposed", "Data unavailable", "In development", "Preliminary", "Inconclusive", "Rejected"}

def save(meta: dict, preds: pd.DataFrame) -> None:
    missing = [k for k in REQUIRED if k not in meta]
    assert not missing, f"missing metadata: {missing}"
    assert meta["task"] in PREFIX
    assert meta["status"] in AUTHOR_STATUSES, "only the auditor may mark Replicated/Validated"
    for k in ("sources", "n_train", "n_val", "n_test", "train_period", "val_period", "test_period"):
        assert k in meta["dataset"], f"dataset.{k} missing"
    prefix = PREFIX[meta["task"]]
    cols = [c[len(prefix):] for c in preds.columns if c.startswith(prefix)]
    assert meta["baseline"] in cols and meta["primary"] in cols, f"baseline/primary not in {cols}"
    for c in ["event_id", "event_time", "season", "split", "y"]:
        assert c in preds.columns, f"predictions missing {c}"
    assert set(preds["split"]) <= {"val", "test"}
    assert not preds["event_id"].duplicated().any(), "duplicate event_id"
    num = preds[[c for c in preds.columns if c.startswith(("p__", "mu__", "sigma__")) or c == "y"]]
    assert np.isfinite(num.to_numpy(float)).all(), "non-finite values"
    for c in preds.columns:
        if c.startswith(("pmf__", "q__")):
            a = np.stack(preds[c].to_numpy()).astype(float)
            assert np.isfinite(a).all(), f"non-finite values in {c}"
            if c.startswith("pmf__"):
                assert (a >= -1e-12).all() and np.allclose(a.sum(axis=1), 1, atol=1e-4), f"{c} rows must sum to 1"
            else:
                assert a.shape[1] == len(meta["quantile_levels"]) and (np.diff(a, axis=1) >= -1e-9).all(), f"bad quantiles {c}"
    if meta["task"] == "binary":
        assert preds["y"].isin([0, 1]).all()
        p = preds[[c for c in preds.columns if c.startswith("p__")]].to_numpy(float)
        assert ((p >= 0) & (p <= 1)).all()
        assert not (preds["y"].nunique() == 1), "y is constant: orientation leaks the outcome"
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(PREDICTIONS / f"{meta['id']}.parquet", index=False)
    meta = {**meta, "saved_at": datetime.now(timezone.utc).isoformat()}
    (EXPERIMENTS / f"{meta['id']}.json").write_text(json.dumps(meta, indent=1, default=str))

def load(exp_id: str):
    return (json.loads((EXPERIMENTS / f"{exp_id}.json").read_text()),
            pd.read_parquet(PREDICTIONS / f"{exp_id}.parquet"))

def all_ids():
    return sorted(p.stem for p in EXPERIMENTS.glob("*.json"))
