"""Evaluation helpers: scores, date-clustered paired bootstrap (apex.metrics), calibration by predicted-strength bin and
by subgroup (conference vs non-conference, data-poor teams, neutral sites, early season)."""
import numpy as np
import pandas as pd
from apex import metrics as M

BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0001]


def ll(y, p):
    return M.log_loss_each(np.asarray(y, float), np.asarray(p, float))


def boot(diff, clusters):
    return M.paired_bootstrap(np.asarray(diff, float), np.asarray(clusters))


def extreme_table(y, p, bins=BINS):
    """Calibration of the favourite: fold p to max(p,1-p) and score whether the favourite won."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    fav = np.where(p >= 0.5, p, 1 - p)
    won = np.where(p >= 0.5, y, 1 - y)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (fav >= lo) & (fav < hi)
        if m.sum() == 0:
            continue
        rows.append(dict(bin=f"{lo:.2f}-{min(hi, 1):.2f}", n=int(m.sum()), mean_p=float(fav[m].mean()), freq=float(won[m].mean()),
                         gap=float(won[m].mean() - fav[m].mean()), ll_sum=float(ll(won[m], fav[m]).sum()),
                         ll_mean=float(ll(won[m], fav[m]).mean())))
    t = pd.DataFrame(rows)
    t["ll_share"] = t.ll_sum / t.ll_sum.sum()
    return t


def subgroup_table(d, models, groups):
    """d has y and p_<model>; groups: dict name -> boolean mask Series. Returns log loss per model per group."""
    rows = []
    for gname, mask in groups.items():
        row = {"group": gname, "n": int(mask.sum())}
        for m in models:
            row[m] = float(np.mean(ll(d.y[mask], d["p__" + m][mask])))
        rows.append(row)
    return pd.DataFrame(rows)
