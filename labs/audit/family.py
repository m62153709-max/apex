"""Family-wise correction over every primary test, recomputed from saved predictions with the auditor's own statistics.

`uv run python -m labs.audit.family` prints the table and writes labs/audit/family.json.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labs.audit.stats import logloss, crps, cluster_test

# minimum meaningful improvement as pre-registered (positive number)
MIN = {"BB-E01": .002, "BB-E02": .05, "BB-E03": .1, "BB-E04": .05, "BB-E05": .1, "BB-E06": .002, "BB-E07": .05,
       "BB-E08": .003, "NFL-E01": .01, "NFL-E02": .005, "NFL-E03": .005, "NFL-E04": .005, "NFL-E05": .2,
       "NFL-E06": .1, "NFL-E07": .005, "NFL-E08": 1.0, "NFL-E09": .3, "MLB-E01": .002, "MLB-E02": .02,
       "MLB-E03": .002, "MLB-E04": .001, "MLB-E05": .0005, "MLB-E06": .0005, "MLB-E07": .5, "INT-E01": .003,
       "INT-E02": .05, "INT-E03": .003, "INT-E04": .05, "TEN-E01": .003, "TEN-E02": .003, "TEN-E03": .003,
       "TEN-E04": .003, "TEN-E05": .05, "TEN-E06": .05, "TEN-E07": .003, "TEN-E08": .003, "TEN-E09": .0005,
       "TEN-E10": .0005}


def one(eid):
    meta = json.loads(Path(f"research/experiments/{eid}.json").read_text())
    d = pd.read_parquet(f"artifacts/predictions/{eid}.parquet")
    d = d[d.split == "test"]
    y, b, p = d.y.to_numpy(float), meta["baseline"], meta["primary"]

    def loss(n):
        if meta["task"] == "binary":
            return logloss(y, d["p__" + n].to_numpy(float))
        return crps(y, d["mu__" + n].to_numpy(float), d["sigma__" + n].to_numpy(float))

    diff = loss(p) - loss(b)
    t = pd.to_datetime(d.event_time, utc=True)
    r = cluster_test(diff, t.dt.strftime("%Y-%m-%d"), n_boot=10000)
    r["p_week"] = cluster_test(diff, t.dt.strftime("%G-%V"), n_boot=1000)["p"]
    r["by_season"] = {int(k): round(float(v), 5) for k, v in pd.Series(diff).groupby(d.season.to_numpy()).mean().items()}
    r["seasons_better"] = sum(v < 0 for v in r["by_season"].values())
    r["seasons"] = len(r["by_season"])
    r["min_effect"] = MIN[eid]
    r["meets_min"] = bool(-r["mean"] >= MIN[eid])
    return r


def adjust(p):
    p = np.asarray(p)
    m, order = len(p), np.argsort(p)
    holm = np.minimum(np.maximum.accumulate(p[order] * (m - np.arange(m))), 1)
    bh = np.minimum(np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1], 1)
    out_h, out_b = np.empty(m), np.empty(m)
    out_h[order], out_b[order] = holm, bh
    return out_h, out_b


def main():
    ids = sorted(MIN)
    assert ids == sorted(p.stem for p in Path("research/experiments").glob("*.json") if not p.stem.startswith("MATH"))
    res = {i: one(i) for i in ids}
    holm, bh = adjust([res[i]["p"] for i in ids])
    holm_w, _ = adjust([res[i]["p_week"] for i in ids])
    for i, h, q, hw in zip(ids, holm, bh, holm_w):
        res[i].update(p_holm=float(h), q_bh=float(q), p_holm_week=float(hw))
        r = res[i]
        print(f"{i:8s} d={r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] p={r['p']:.1e} holm={h:.1e} bh={q:.1e} "
              f"holm_week={hw:.1e} min_ok={r['meets_min']} seasons={r['seasons_better']}/{r['seasons']}")
    Path("labs/audit/family.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
