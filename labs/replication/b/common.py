"""Shared helpers for replication agent B."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from apex import ROOT, SEED, experiment

OUT = ROOT / "labs" / "replication" / "b" / "results"


def boot_diff(a, b, clusters, n=4000):
    """Mean paired loss difference a-b with a cluster-bootstrap 95% interval."""
    d = pd.DataFrame({"d": np.asarray(a, float) - np.asarray(b, float), "c": np.asarray(clusters)})
    g = d.groupby("c")["d"].agg(["sum", "size"])
    s, m = g["sum"].to_numpy(), g["size"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(s), (n, len(s)))
    bs = s[idx].sum(1) / m[idx].sum(1)
    return {"diff": float(d.d.mean()), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975))}


def ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print(json.dumps(obj, indent=1, default=float))


def save(exp_id, preds, *, sport, title, task, models, baseline, primary, sources, train, weaknesses,
         interpretation, status, module, hypotheses=(), ablations=None, next_action="Audit."):
    v, t = preds[preds.split == "val"], preds[preds.split == "test"]
    per = lambda f: f"{f.season.min()}-{f.season.max()}" if len(f) else "none"
    meta = {"id": exp_id, "agent": "replication-b", "phase": 2, "sport": sport, "title": title,
            "hypothesis_ids": list(hypotheses), "task": task,
            "dataset": {"sources": sources, "n_train": train[0], "n_val": int(len(v)), "n_test": int(len(t)),
                        "train_period": train[1], "val_period": per(v), "test_period": per(t)},
            "models": {k: {"description": d, "params": p, "complexity": c} for k, (d, p, c) in models.items()},
            "baseline": baseline, "primary": primary, "status": status, "interpretation": interpretation,
            "weaknesses": weaknesses, "next_action": next_action,
            "run_command": f"uv run python -m labs.replication.b.{module}"}
    if ablations:
        meta["ablations"] = ablations
    experiment.save(meta, preds)
