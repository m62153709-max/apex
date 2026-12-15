"""Auditor calibration of NCAAM win probabilities and margin quantiles (test, and holdout). `uv run python -m labs.audit.phase3_bb.calib_ncaam`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def rel(y, p):
    b = pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001], include_lowest=True)
    t = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b", observed=True).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    return [[str(i), int(r.n), round(r.p, 4), round(r.y, 4)] for i, r in t.iterrows()], float((t.n * (t.p - t.y).abs()).sum() / t.n.sum())


def main():
    out = {}
    for i in (50, 57):
        d = pd.read_parquet(f"artifacts/predictions/BB-E{i}.parquet")
        d = d[d.split == "test"]
        for n in [c[3:] for c in d if c.startswith("p__")]:
            t, e = rel(d.y.to_numpy(float), d["p__" + n].to_numpy(float))
            out[f"E{i}_{n}"] = {"ece": e, "bins": t}
    meta = json.loads(Path("research/experiments/BB-E51.json").read_text())
    a = np.asarray(meta["quantile_levels"])
    d = pd.read_parquet("artifacts/predictions/BB-E51.parquet")
    d = d[d.split == "test"]
    y = d.y.to_numpy(float)
    for n in ("kf_T1v", "kf_G0", "phase1_ridge_full"):
        q = np.stack(d["q__" + n].to_numpy()).astype(float)
        out[f"E51_{n}_below"] = {str(lv): round(float(np.mean(y <= q[:, j])), 4) for j, lv in enumerate(a) if lv in (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)}
        out[f"E51_{n}_cover80"] = float(np.mean((y >= q[:, list(a).index(0.1)]) & (y <= q[:, list(a).index(0.9)])))
    Path("labs/audit/phase3_bb/calib_ncaam.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "bins"} if isinstance(v, dict) and "bins" in v else v)


if __name__ == "__main__":
    main()
