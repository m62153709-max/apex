"""Auditor's own rescoring of Phase III basketball experiments from saved predictions (own loss code, corrected
quantile-level weights, date- and game-clustered tests). `uv run python -m labs.audit.phase3_bb.rescore`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from labs.audit.stats import cluster_test

OUT = Path("labs/audit/phase3_bb/rescore.json")
IDS = [f"BB-E{i}" for i in (19, 20, 21, 29, 30, 31, 32, 33, 39, 40, 41, 42, 46, *range(49, 59))]


def loss(meta, d, n):
    y = d.y.to_numpy(float)
    t = meta["task"]
    if t == "binary":
        p = np.clip(d["p__" + n].to_numpy(float), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if t == "count":
        p = np.stack(d["pmf__" + n].to_numpy()).astype(float)
        c = np.cumsum(p, axis=1)
        obs = (np.arange(p.shape[1])[None, :] >= y[:, None]).astype(float)
        return ((c - obs) ** 2).sum(axis=1)
    if t == "quantile":
        q = np.stack(d["q__" + n].to_numpy()).astype(float)
        a = np.asarray(meta["quantile_levels"])
        e = y[:, None] - q
        pin = np.maximum(a * e, (a - 1) * e)
        w = np.diff(np.concatenate([[0], (a[1:] + a[:-1]) / 2, [1]]))
        return 2 * pin @ w
    mu, s = d["mu__" + n].to_numpy(float), d["sigma__" + n].to_numpy(float)
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def main():
    res = {}
    for i in IDS:
        meta = json.loads(Path(f"research/experiments/{i}.json").read_text())
        d = pd.read_parquet(f"artifacts/predictions/{i}.parquet")
        d = d[d.split == "test"].reset_index(drop=True)
        pre = {"binary": "p__", "count": "pmf__", "quantile": "q__", "continuous": "mu__"}[meta["task"]]
        names = [c[len(pre):] for c in d if c.startswith(pre)]
        prim, base = meta["primary"], meta["baseline"]
        lp = loss(meta, d, prim)
        t = pd.to_datetime(d.event_time, utc=True)
        day = t.dt.strftime("%Y-%m-%d")
        game = d.event_id.astype(str).str.split("_").str[0]
        r = {"task": meta["task"], "primary": prim, "baseline": base, "n": len(d), "levels": {}, "cmp": {}}
        for n in names:
            ln = loss(meta, d, n)
            r["levels"][n] = float(ln.mean())
            if n == prim:
                continue
            diff = lp - ln
            c = cluster_test(diff, day, n_boot=4000)
            c["p_game"] = cluster_test(diff, game, n_boot=1000)["p"]
            c["lo_game"], c["hi_game"] = (lambda z: (z["lo"], z["hi"]))(cluster_test(diff, game, n_boot=2000))
            c["by_season"] = {int(k): round(float(v), 5) for k, v in pd.Series(diff).groupby(d.season.to_numpy()).mean().items()}
            r["cmp"][n] = c
        res[i] = r
        b = r["cmp"].get(base)
        print(i, meta["task"], f"prim={prim} base={base} n={len(d)} levels(prim)={r['levels'][prim]:.5f}",
              (f"d_base={b['mean']:+.5f} [{b['lo']:+.5f},{b['hi']:+.5f}] game[{b['lo_game']:+.5f},{b['hi_game']:+.5f}] p={b['p']:.2g}" if b else ""), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
