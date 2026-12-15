"""Auditor's own recomputation of batch-one primaries (BB-E09..18, TEN-E11..16, INT-E05..09, REP-E*) from saved
predictions, with own CRPS / log loss and date- and week-clustered tests. `uv run python -m labs.audit.phase2.b1_rescore`"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labs.audit.stats import cluster_test

OUT = Path("labs/audit/phase2/b1_rescore.json")
IDS = ([f"BB-E{i:02d}" for i in range(9, 19)] + [f"TEN-E{i}" for i in range(11, 17)]
       + [f"INT-E{i:02d}" for i in range(5, 10)]
       + [f"REP-E{i:02d}" for i in (*range(1, 8), *range(20, 26))])


def losses(meta, d, name):
    y = d.y.to_numpy(float)
    t = meta["task"]
    if t == "binary":
        p = np.clip(d["p__" + name].to_numpy(float), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if t == "count":  # ranked probability score, computed exactly on the integer support
        p = np.stack(d["pmf__" + name].to_numpy()).astype(float)
        c = np.cumsum(p, axis=1)
        obs = (np.arange(p.shape[1])[None, :] >= y[:, None]).astype(float)
        return ((c - obs) ** 2).sum(axis=1)
    if t == "quantile":  # CRPS = 2 * integral of pinball loss, trapezoid in the levels with flat ends
        q = np.stack(d["q__" + name].to_numpy()).astype(float)
        a = np.asarray(meta["quantile_levels"])
        e = y[:, None] - q
        pin = np.maximum(a * e, (a - 1) * e)
        w = np.diff(np.concatenate([[0], (a[1:] + a[:-1]) / 2, [1]]))
        return 2 * pin @ w
    mu = d["mu__" + name].to_numpy(float)
    if "sigma__" + name not in d:
        return np.abs(y - mu)
    from scipy.stats import norm
    s = d["sigma__" + name].to_numpy(float)
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def main():
    res = {}
    for i in IDS:
        f = Path(f"research/experiments/{i}.json")
        if not f.exists():
            continue
        meta = json.loads(f.read_text())
        d = pd.read_parquet(f"artifacts/predictions/{i}.parquet")
        d = d[d.split == "test"].reset_index(drop=True)
        b, p = meta["baseline"], meta["primary"]
        lb, lp = losses(meta, d, b), losses(meta, d, p)
        diff = lp - lb
        t = pd.to_datetime(d.event_time, utc=True)
        r = cluster_test(diff, t.dt.strftime("%Y-%m-%d"), n_boot=4000)
        r["p_week"] = cluster_test(diff, t.dt.strftime("%G-%V"), n_boot=2000)["p"]
        r["base"], r["prim"], r["n"] = float(lb.mean()), float(lp.mean()), int(len(d))
        r["by_season"] = {int(k): round(float(v), 6) for k, v in pd.Series(diff).groupby(d.season.to_numpy()).mean().items()}
        r["task"], r["primary"], r["baseline"], r["author"] = meta["task"], p, b, meta["status"]
        if "group__appeared" in d:
            a = d.group__appeared.to_numpy() == 1
            r["appeared_only"] = {"n": int(a.sum()), "delta": float(diff[a].mean())}
        res[i] = r
        print(f"{i:8s} n={r['n']:7d} base={r['base']:.5f} prim={r['prim']:.5f} d={r['mean']:+.5f} "
              f"[{r['lo']:+.5f},{r['hi']:+.5f}] p={r['p']:.1e} pw={r['p_week']:.1e} seasons={r['by_season']}"
              + (f" appeared={r['appeared_only']['delta']:+.5f}" if 'appeared_only' in r else ""))
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
