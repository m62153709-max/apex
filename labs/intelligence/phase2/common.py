"""Scoring-rule helpers and saving for the Phase II intelligence experiments."""
import numpy as np
import pandas as pd

from apex import experiment, metrics as M


def each(d, name, task):
    if task == "binary":
        return M.log_loss_each(d.y, d["p__" + name])
    return M.crps_gaussian_each(d.y, d["mu__" + name], d["sigma__" + name])


def compare(d, a, b, task):
    """Paired date-clustered bootstrap of loss(a) - loss(b)."""
    day = pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d")
    r = M.paired_bootstrap(each(d, a, task) - each(d, b, task), day)
    return {"delta": round(float(r["mean"]), 5), "ci95": [round(float(v), 5) for v in r["ci95"]], "n": int(len(d))}


def save(meta, preds, min_effect):
    t = preds[preds.split == "test"]
    r = compare(t, meta["primary"], meta["baseline"], meta["task"])
    meta["status"] = ("Preliminary" if r["ci95"][1] < 0 and r["delta"] <= min_effect
                      else "Rejected" if r["delta"] >= 0 else "Inconclusive")
    meta["phase"] = 2
    meta.setdefault("agent", "intelligence")
    meta["interpretation"] = (f"Test {meta['primary']} minus {meta['baseline']}: {r['delta']:+.4f}, 95% CI "
                              f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}], n={r['n']}. " + meta.get("interpretation", ""))
    experiment.save(meta, preds)
    print(meta["id"], meta["status"], meta["interpretation"])
    return r
