"""Audit: future-outcome perturbation of the Phase IV rate-engine features (pos_allowance ratios; EW history sums; adjusted histories).
Scramble pts/reb/ast/fg3a/fg3m/min of all rows in games after T, recompute, compare rows before T."""
import json, numpy as np, pandas as pd
from apex import ROOT
from labs.basketball.phase4.player import perf_engine as E
f=E.load(); T=pd.Timestamp("2025-01-01T00:00Z"); tip=pd.to_datetime(f.tip,utc=True)
late=(tip>T).to_numpy(); rng=np.random.default_rng(1); ii=np.flatnonzero(late)
g=f.copy()
for c in ["min","pts","reb","ast","fg3a","fg3m","played"]:
    v=g[c].to_numpy().copy(); v[ii]=v[rng.permutation(ii)]; g[c]=v
early=(tip<T-pd.Timedelta(days=1)).to_numpy(); out={}
for k,kw in {"pos1500":dict(kappa=1500,role_split=False),"pr1500":dict(kappa=1500,role_split=True)}.items():
    a=E.pos_allowance(f,**kw); b=E.pos_allowance(g,**kw)
    out[k]={s:float(np.abs(a[s][early]-b[s][early]).max()) for s in E.STATS}; out[k+"_late_changed"]={s:float((np.abs(a[s][late]-b[s][late])>1e-9).mean()) for s in E.STATS}
for s in ["pts","fg3m"]:
    ya=f[s].to_numpy(float)[:,None]; yb=g[s].to_numpy(float)[:,None]
    sa=E.ew_pre(f,ya,E.DEC_NEW); sb=E.ew_pre(g,yb,E.DEC_NEW)
    out["ew_"+s]=float(np.abs(sa[early]-sb[early]).max()); out["ew_late_changed_"+s]=float((np.abs(sa[late]-sb[late]).max(axis=(1,2))>1e-6).mean())
print(out); json.dump(out,open(ROOT/"labs/audit/phase4_nba_player/leak_perf.json","w"),indent=1)
