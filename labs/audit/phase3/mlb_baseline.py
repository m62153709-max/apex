"""Strengthen the MLB-E25 log5 baseline by post-hoc recalibration fitted on VALIDATION only (2022-23): log p' = a log p_log5 + b_c
(8 parameters), and a 2-model geometric blend with the league pmf; evaluate on test vs dyn_full. 
  uv run python -m labs.audit.phase3.mlb_baseline"""
import json
import numpy as np, pandas as pd
from scipy.optimize import minimize
from apex import ROOT
d = pd.read_parquet(ROOT / "artifacts/predictions/MLB-E25.parquet")
e = pd.read_parquet(ROOT / "artifacts/predictions/MLB-E21.parquet", columns=["event_id", "pmf__league"]).set_index("event_id")
st = lambda c: np.stack(c.to_numpy()).astype(np.float64)
y = d.y.to_numpy().astype(int); va = (d.split == "val").to_numpy(); te = ~va
L5, DY, MN = [np.log(np.clip(st(d[f"pmf__{k}"]), 1e-12, 1)) for k in ("log5", "dyn_full", "multinom")]
LG = np.log(np.clip(st(e.reindex(d.event_id)["pmf__league"]), 1e-12, 1))
def lsm(z): z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def nll(par, X, m): 
    a, c, b = par[0], par[1], par[2:]
    z = a * X[m] + c * LG[m] + b
    return -lsm(z)[np.arange(m.sum()), y[m]].mean()
r = minimize(nll, np.r_[1.0, 0.0, np.zeros(7)], args=(L5, va), method="L-BFGS-B")
lp = lambda X, m, par: -lsm(par[0] * X[m] + par[1] * LG[m] + par[2:])[np.arange(m.sum()), y[m]]
out = {"par": r.x.tolist(), "val_log5": float(-L5[va][np.arange(va.sum()), y[va]].mean() * -1), }
base_te = -L5[te][np.arange(te.sum()), y[te]]; rec_te = lp(L5, te, r.x); dy_te = -DY[te][np.arange(te.sum()), y[te]]; mn_te = -MN[te][np.arange(te.sum()), y[te]]
day = pd.to_datetime(d.event_time[te]).dt.strftime("%Y-%m-%d").to_numpy()
def boot(x, cl, B=2000):
    _, inv = np.unique(cl, return_inverse=True); s = np.bincount(inv, weights=x); c = np.bincount(inv).astype(float)
    j = np.random.default_rng(1).integers(0, len(s), (B, len(s))); b = s[j].sum(1) / c[j].sum(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
out["test_means"] = {"log5": float(base_te.mean()), "log5_recal_on_val": float(rec_te.mean()), "multinom": float(mn_te.mean()), "dyn_full": float(dy_te.mean())}
out["recal_minus_log5"] = boot(rec_te - base_te, day)
out["dyn_minus_recal"] = boot(dy_te - rec_te, day)
out["dyn_minus_multinom"] = boot(dy_te - mn_te, day)
print(json.dumps(out, indent=1)); json.dump(out, open(ROOT / "labs/audit/phase3/mlb_baseline.json", "w"), indent=1)
