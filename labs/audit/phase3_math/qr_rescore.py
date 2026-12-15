"""Audit MATH-E34..E36: own quantile CRPS (level-width weights), clustered bootstrap, non-inferiority margin check.
uv run python -m labs.audit.phase3_math.qr_rescore"""
import json
import numpy as np, pandas as pd
from apex import ROOT
OUT = ROOT / "labs/audit/phase3_math"
LV = np.array([0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975])
edges = np.concatenate([[0], (LV[1:] + LV[:-1]) / 2, [1]]); W = np.diff(edges)

def ql(y, q):
    r = y[:, None] - q
    return 2 * (np.maximum(LV * r, (LV - 1) * r) * W).sum(1)

def ql_plain(y, q):   # unweighted mean pinball x 2 x 9/... (for sensitivity: equal weights)
    r = y[:, None] - q
    return 2 * np.maximum(LV * r, (LV - 1) * r).mean(1)

def boot(diff, cl, B=4000, seed=7):
    _, inv = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    s, c = np.bincount(inv, weights=diff), np.bincount(inv).astype(float)
    k = len(s); rng = np.random.default_rng(seed); j = rng.integers(0, k, (B, k))
    b = s[j].sum(1) / c[j].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(diff.mean()), lo=float(lo), hi=float(hi), k=int(k), p=float(min(1, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1 / B)))

res = {}
for e in ("MATH-E34", "MATH-E35", "MATH-E36"):
    d = pd.read_parquet(ROOT / f"artifacts/predictions/{e}.parquet")
    d = d[d.split == "test"].reset_index(drop=True)
    y = d.y.to_numpy(float)
    Q = {n[3:]: np.stack(d[n].to_numpy()).astype(float) for n in d.columns if n.startswith("q__")}
    L = {n: ql(y, q) for n, q in Q.items()}
    day = pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    game = d.event_id.str.split(":").str[0].to_numpy()
    player = d.event_id.str.split(":").str[1].to_numpy()
    week = pd.to_datetime(d.event_time, utc=True).dt.strftime("%G-%V").to_numpy()
    r = {"n": len(d), "means": {n: float(v.mean()) for n, v in L.items()}}
    ref = L["blend"].mean()
    r["aqr_minus_blend"] = {c: boot(L["aqr"] - L["blend"], v) for c, v in dict(day=day, week=week, game=game, player=player).items()}
    r["pct_of_blend"] = {c: {k: v[k] / ref * 100 for k in ("mean", "lo", "hi")} for c, v in r["aqr_minus_blend"].items()}
    r["aqr_minus_qgb"] = boot(L["aqr"] - L["qgb"], day)
    r["aqr_minus_mc"] = boot(L["aqr"] - L["mc"], day)
    r["by_season"] = {int(s): float((L["aqr"] - L["blend"])[d.season.to_numpy() == s].mean()) for s in np.unique(d.season)}
    r["plain_pinball_aqr_minus_blend"] = float((ql_plain(y, Q["aqr"]) - ql_plain(y, Q["blend"])).mean())
    # mean pinball vs the exact discrete check: apex.metrics version
    from apex import metrics as M
    r["apex_metric_aqr"] = float(M.quantile_crps_each(y, Q["aqr"], LV).mean())
    r["my_metric_aqr"] = float(L["aqr"].mean())
    r["upper_ci_pct"] = max(v["hi"] for v in r["aqr_minus_blend"].values()) / ref * 100
    r["coverage80"] = {n: float(np.mean((y >= q[:, 2]) & (y <= q[:, 6]))) for n, q in Q.items()}
    r["coverage95"] = {n: float(np.mean((y >= q[:, 0]) & (y <= q[:, 8]))) for n, q in Q.items()}
    # tail pinball losses for the extremes
    res[e] = r
    print(e, r["means"], "\n  aqr-blend", {c: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4), v['k']) for c, v in r["aqr_minus_blend"].items()}, "upperCI% ", round(r["upper_ci_pct"], 3), "\n  seasons", r["by_season"], "apex", r["apex_metric_aqr"], r["my_metric_aqr"])
json.dump(res, open(OUT / "qr_rescore.json", "w"), indent=1)
