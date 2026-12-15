"""Shared helpers for the cross-sport mathematics studies (reads lab predictions, never writes them)."""
import json

import numpy as np
import pandas as pd

from apex import ROOT, experiment, metrics as M

HERE = ROOT / "labs" / "mathematics"
CLIP = 1e-6


def logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def delta(y, a, b, t):
    """Bootstrap CI of log loss(a) - log loss(b)."""
    days = pd.to_datetime(t, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    return M.paired_bootstrap(M.log_loss_each(y, a) - M.log_loss_each(y, b), days)


def decide(d, min_effect):
    lo, hi = d["ci95"]
    if hi < 0 and -d["mean"] >= min_effect:
        return "Preliminary"
    if d["mean"] >= 0 or lo > -min_effect:
        return "Rejected"
    return "Inconclusive"


def save(eid, src_meta, sport, title, task, preds, baseline, primary, models, hyps, min_effect, module,
         weaknesses, ablations=None, sources=None, periods=None):
    """Decide status from the test comparison and store through the shared contract."""
    t = preds[preds.split == "test"]
    days = pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    y = t.y.to_numpy(float)
    if task == "binary":
        loss = lambda n: M.log_loss_each(y, t[f"p__{n}"].to_numpy(float))
    else:
        loss = lambda n: M.crps_gaussian_each(y, t[f"mu__{n}"].to_numpy(float), t[f"sigma__{n}"].to_numpy(float))
    d = M.paired_bootstrap(loss(primary) - loss(baseline), days)
    status = decide(d, min_effect)
    ds = dict(src_meta["dataset"]) if src_meta else {}
    ds.update({"n_val": int((preds.split == "val").sum()), "n_test": int((preds.split == "test").sum())})
    ds.update(periods or {})
    if sources:
        ds["sources"] = sources
    experiment.save({
        "id": eid, "agent": "apex-mathematics", "sport": sport, "title": title, "hypothesis_ids": hyps,
        "task": task, "dataset": ds, "models": models, "baseline": baseline, "primary": primary,
        "status": status,
        "interpretation": f"Test {'log loss' if task == 'binary' else 'CRPS'} primary minus baseline "
                          f"{d['mean']:+.4f} (95% CI {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f}); "
                          f"pre-set minimum improvement {min_effect}.",
        "weaknesses": weaknesses, "next_action": "Independent audit.",
        "run_command": f"uv run python -m labs.mathematics.{module}", **({"ablations": ablations} if ablations else {}),
    }, preds)
    print(eid, status, f"{d['mean']:+.5f} [{d['ci95'][0]:+.5f},{d['ci95'][1]:+.5f}]", title)
    return d


def md(model_desc, complexity="low", params=None):
    return {"description": model_desc, "complexity": complexity, "params": params or {}}
