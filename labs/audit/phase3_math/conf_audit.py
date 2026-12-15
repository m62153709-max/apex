"""Audit MATH-E39/E40 from saved predictions: own CRPS, per-experiment effects with day-cluster CIs, experiment-level pooling
(unweighted mean, random-effects DL, bootstrap over experiments and over source families), leave-out checks, and a time-ordering
check of the calibration window (source val rows strictly before test rows).
uv run python -m labs.audit.phase3_math.conf_audit"""
import json, math
import numpy as np, pandas as pd
from scipy.stats import norm
from apex import ROOT
OUT = ROOT / "labs/audit/phase3_math"
LV = np.array([0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975])
edges = np.concatenate([[0], (LV[1:] + LV[:-1]) / 2, [1]]); W = np.diff(edges)
def qloss(y, q):
    r = y[:, None] - q
    return 2 * (np.maximum(LV * r, (LV - 1) * r) * W).sum(1)
def crps_g(y, m, s):
    z = (y - m) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
def clboot(x, cl, B=2000, seed=5):
    _, inv = np.unique(cl, return_inverse=True)
    s, c = np.bincount(inv, weights=x), np.bincount(inv).astype(float)
    k = len(s); rng = np.random.default_rng(seed); j = rng.integers(0, k, (B, k)); return s[j].sum(1) / c[j].sum(1)
res = {}
# ---------------- E40 Gaussian
d = pd.read_parquet(ROOT / "artifacts/predictions/MATH-E40.parquet")
d["src"] = d.event_id.str.split(":").str[0]
d["day"] = pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d")
d["l0"] = crps_g(d.y.to_numpy(float), d.mu__orig.to_numpy(), d.sigma__orig.to_numpy())
d["l1"] = crps_g(d.y.to_numpy(float), d.mu__conf.to_numpy(), d.sigma__conf.to_numpy())
rows = []
for s, g in d.groupby("src"):
    base = g.l0.mean()
    b = clboot((g.l1 - g.l0).to_numpy() / base, g.day.to_numpy())
    rows.append(dict(src=s, n=len(g), base=base, rel=float((g.l1 - g.l0).mean() / base), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                     se=float(b.std()), n_days=int(g.day.nunique()), sigma_ratio=float((g.sigma__conf / g.sigma__orig).mean())))
P = pd.DataFrame(rows).sort_values("rel")
print(P.to_string(float_format=lambda x: f"{x:.4f}"))
def pooled_rowweighted(df):   # lab estimator: each experiment normalised by own baseline, rows pooled
    base = df.groupby("src").l0.transform("mean")
    x = ((df.l1 - df.l0) / base)
    b = clboot(x.to_numpy(), df.day.to_numpy())
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
res["lab_pooled_rowweighted_day_cluster"] = pooled_rowweighted(d)
for lab, drop in {"drop_MLB-E07": ["MLB-E07"], "drop_MLB-E07_TEN-E05_E06": ["MLB-E07", "TEN-E05", "TEN-E06"], "drop_TEN": ["TEN-E05", "TEN-E06"]}.items():
    res[lab] = pooled_rowweighted(d[~d.src.isin(drop)])
# experiment-level
rel = P.rel.to_numpy(); se = P.se.to_numpy()
res["unweighted_mean_rel"] = float(rel.mean()); res["median_rel"] = float(np.median(rel))
rng = np.random.default_rng(1); bs = [rng.choice(rel, len(rel)).mean() for _ in range(10000)]
res["unweighted_mean_boot_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res["n_pos"], res["n_neg"], res["n"] = int((rel > 0).sum()), int((rel < 0).sum()), len(rel)
# DerSimonian-Laird random effects
w = 1 / se ** 2; fe = (w * rel).sum() / w.sum(); Q = (w * (rel - fe) ** 2).sum(); k = len(rel)
tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); wr = 1 / (se ** 2 + tau2); re = (wr * rel).sum() / wr.sum(); sere = 1 / math.sqrt(wr.sum())
res["random_effects"] = dict(mean=float(re), se=float(sere), ci=[float(re - 1.96 * sere), float(re + 1.96 * sere)], tau=float(math.sqrt(tau2)), Q=float(Q), k=k)
# family-level: collapse by sport/lab prefix (experiments in a family share games)
P["fam"] = P.src.str.split("-").str[0]
fam = P.groupby("fam").apply(lambda g: np.average(g.rel, weights=g.n)); res["family_weighted_rel"] = fam.to_dict()
res["family_unweighted_mean"] = float(fam.mean())
res["share_of_pooled_gain_from_top3"] = None
x = d.assign(c=(d.l1 - d.l0)); tot = (d.l1 - d.l0 / 1).sum()
base = d.groupby("src").l0.transform("mean"); xr = (d.l1 - d.l0) / base
cont = xr.groupby(d.src).sum() / xr.sum(); res["row_contribution_share"] = cont.sort_values(ascending=False).head(6).to_dict()
res["row_share_MLB-E07"] = float((d.src == "MLB-E07").mean())
# game-overlap: how many distinct events across experiments (same game in several sources)
res["n_rows"], res["n_distinct_ev_suffix"] = len(d), int(d.event_id.str.split(":").str[1].nunique())
# time order of calibration: source val vs test
src_val_end = {}
for s in P.src:
    p = pd.read_parquet(ROOT / f"artifacts/predictions/{s}.parquet", columns=["event_time", "split"])
    t = pd.to_datetime(p.event_time, utc=True)
    src_val_end[s] = dict(val_max=str(t[p.split == "val"].max())[:10], test_min=str(t[p.split == "test"].min())[:10], ok=bool(t[p.split == "val"].max() < t[p.split == "test"].min()), n_val=int((p.split == "val").sum()))
res["time_order"] = src_val_end
res["time_order_all_ok"] = all(v["ok"] for v in src_val_end.values())
res["per_experiment"] = P.to_dict("records")
json.dump(res, open(OUT / "conf_e40.json", "w"), indent=1, default=float)
print({k: v for k, v in res.items() if k not in ("per_experiment", "time_order")})
print({k: v for k, v in src_val_end.items() if not v["ok"]})
