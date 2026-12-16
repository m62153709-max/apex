"""Audit BB-E64: saved scaled energy scores / PRA CRPS with clusters; own PRA quantile CRPS from saved quantiles; correlation recovery;
frozen_copula variants; antithetic check on draws (independent-draw pairs)."""
import json, numpy as np, pandas as pd
from apex import ROOT
from labs.basketball.phase4.player import common as C, perf_engine as E
OUT=ROOT/"labs/audit/phase4_nba_player"
L9=np.array([.025,.05,.1,.25,.5,.75,.9,.95,.975])
def qloss(y,q):
    w=np.diff(np.concatenate([[0],(L9[1:]+L9[:-1])/2,[1]])); r=y[:,None]-q; return 2*(np.maximum(L9*r,(L9-1)*r)*w).sum(1)
def cb(d,cl,n=2000):
    codes,uni=pd.factorize(cl); k=len(uni); s=np.bincount(codes,weights=d); c=np.bincount(codes).astype(float)
    r=np.random.default_rng(3).integers(0,k,(n,k)); m=s[r].sum(1)/c[r].sum(1); return [float(d.mean()),float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
f=E.load(); fr=json.load(open(C.OUT/"frozen_copula.json")); print(fr)
a=[np.load(C.OUT/f"cop_test_{s}.npz") for s in C.TEST]
cat=lambda k: np.concatenate([x[k] for x in a])
idx=cat("idx"); gm=f.game_id.to_numpy()[idx]; pl=f.athlete_id.to_numpy()[idx]
dt=pd.to_datetime(f.tip.to_numpy()[idx],utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d").to_numpy()
names=[k[:-4] for k in a[0].files if k.endswith("__es")]; print(names)
res={"n":len(idx),"es_mean":{n:float(cat(n+"__es").mean()) for n in names},"pra_crps_mean":{n:float(cat(n+"__pra_crps").mean()) for n in names},"pra_logs_mean":{n:float(cat(n+"__pra_logs").mean()) for n in names}}
res["corr"]={n:[float(x[n+"__corr_pts_3pm"][0]) for x in a] for n in names}; res["obs_corr"]=[float(x["obs_corr_pts_3pm"][0]) for x in a]
res["es_diff_vs_indep"]={}
for n in names:
    if n=="indep": continue
    d=cat(n+"__es")-cat("indep__es"); res["es_diff_vs_indep"][n]={c:cb(d,cl) for c,cl in (("game",gm),("date",dt),("pl",pl))}
    res["es_diff_vs_indep"][n]["rel_pct_game"]=[100*v/res["es_mean"]["indep"] for v in res["es_diff_vs_indep"][n]["game"]]
res["pra_crps_diff"]={}
for n in names:
    if n=="indep": continue
    d=cat(n+"__pra_crps")-cat("indep__pra_crps"); res["pra_crps_diff"][n]={c:cb(d,cl) for c,cl in (("game",gm),("date",dt),("pl",pl))}
# own PRA quantile CRPS from saved quantiles (9 levels) vs sample-CRPS
y=cat("y_pra"); res["own_q_pra"]={n:float(qloss(y,cat(n+"__qpra")).mean()) for n in names}
res["own_q_diff_s_gauss_vs_indep"]=cb(qloss(y,cat("s_gauss__qpra"))-qloss(y,cat("indep__qpra")),gm)
# is the structural comparison like-for-like? s_indep vs indep (structure alone, no dependence)
res["es_s_indep_minus_indep"]=cb(cat("s_indep__es")-cat("indep__es"),gm)
res["es_s_gauss_minus_gauss"]=cb(cat("s_gauss__es")-cat("gauss__es"),gm)
json.dump(res,open(OUT/"e64_rescore.json","w"),indent=1)
print(json.dumps({k:res[k] for k in ("es_mean","pra_crps_mean","pra_logs_mean","corr","obs_corr","own_q_pra","own_q_diff_s_gauss_vs_indep","es_s_indep_minus_indep","es_s_gauss_minus_gauss")},indent=0))
for n,v in res["es_diff_vs_indep"].items(): print(n,"ES rel%",[round(x,3) for x in v["rel_pct_game"]],"date",[round(x,4) for x in v["date"]],"pl",[round(x,4) for x in v["pl"]])
for n,v in res["pra_crps_diff"].items(): print(n,"PRA",[round(x,4) for x in v["game"]],[round(x,4) for x in v["pl"]])
