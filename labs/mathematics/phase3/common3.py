"""Shared Phase III helpers: saving, status rule, clustered bootstrap, Holm."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from apex import experiment, metrics as M

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)


def day_of(t):
    return pd.to_datetime(t, utc=True).dt.strftime("%Y-%m-%d").to_numpy()


def decide(mean, ci, min_effect):
    lo, hi = ci
    if hi < 0 and -mean >= min_effect:
        return "Preliminary"
    if mean >= 0 or lo > -min_effect:
        return "Rejected"
    return "Inconclusive"


def compare(loss_a, loss_b, days, min_effect):
    """Primary a (challenger) minus baseline b; negative is better."""
    d = M.paired_bootstrap(np.asarray(loss_a) - np.asarray(loss_b), days)
    d["status"] = decide(d["mean"], d["ci95"], min_effect)
    d["min_effect"] = min_effect
    return d


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p))
        out[name] = run
    return out


def save_experiment(meta, preds, status_from=None):
    base = {"agent": "apex-mathematics", "phase": 3,
            "run_command": meta.pop("run_command")}
    experiment.save({**base, **meta}, preds)
