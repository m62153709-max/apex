"""Auditor's calibration / coverage / PIT from saved test predictions. `uv run python -m labs.audit.phase3_bb.calib`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def load(i):
    meta = json.loads(Path(f"research/experiments/BB-E{i}.json").read_text())
    d = pd.read_parquet(f"artifacts/predictions/BB-E{i}.parquet")
    return meta, d[d.split == "test"].reset_index(drop=True)


def main():
    out = {}
    rng = np.random.default_rng(1)
    # E19 reliability
    meta, d = load(19)
    y = d.y.to_numpy(float)
    for n in ("hb_xgb", "phase2_xgb", "logit_absence"):
        p = d["p__" + n].to_numpy(float)
        bins = pd.cut(p, [0, .02, .1, .3, .5, .7, .9, .98, 1.0001], include_lowest=True)
        t = pd.DataFrame({"p": p, "y": y, "b": bins}).groupby("b", observed=True).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
        out[f"E19_{n}_reliability"] = t.round(4).reset_index().astype({"b": str}).values.tolist()
        out[f"E19_{n}_ece"] = float((t.n * (t.p - t.y).abs()).sum() / t.n.sum())
    # E20/E21 interval coverage and quantile calibration
    for i in (20, 21):
        meta, d = load(i)
        a = np.asarray(meta["quantile_levels"])
        y = d.y.to_numpy(float)
        for n in ("mix_full", "B2", "phase2_boost") if i == 20 else ("mix_full", "B2"):
            q = np.stack(d["q__" + n].to_numpy()).astype(float)
            cover = {f"{lv}": float(np.mean(y <= q[:, j])) for j, lv in enumerate(a) if lv in (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)}
            out[f"E{i}_{n}_below_level"] = cover
            if i == 20:
                z = y == 0
                out[f"E{i}_{n}_below_median_when_dnp"] = float(np.mean(y[z] <= q[z, list(a).index(0.5)]))
    # perf pmf PIT / coverage
    for i in (29, 30, 31, 32, 33):
        meta, d = load(i)
        y = d.y.to_numpy(int)
        for n in ("decomp", "full", "simple") if i in (29, 33) else ("full", "simple"):
            P = np.stack(d["pmf__" + n].to_numpy()).astype(float)
            c = np.cumsum(P, axis=1)
            idx = np.arange(len(y))
            hi = c[idx, np.minimum(y, P.shape[1] - 1)]
            lo = hi - P[idx, np.minimum(y, P.shape[1] - 1)]
            u = lo + rng.random(len(y)) * (hi - lo)
            h = np.histogram(u, bins=10, range=(0, 1))[0] / len(y)
            lo90, hi90 = (c < 0.05).sum(1), (c < 0.95).sum(1)
            out[f"E{i}_{n}"] = {"pit_deciles": [round(float(x), 4) for x in h], "cover90": float(np.mean((y >= lo90) & (y <= hi90))),
                                "mean_pmf": float(np.mean((P * np.arange(P.shape[1])).sum(1))), "mean_y": float(y.mean())}
    Path("labs/audit/phase3_bb/calib.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
