"""Audit BB-E59/E65: own rescoring from saved predictions, three clusters (date, game, player), population-leak diagnostics."""
import json, numpy as np, pandas as pd
from apex import ROOT
OUT = ROOT/"labs/audit/phase4_nba_player"
def ll(y,p):
    p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
def cboot(d, cl, n=2000, seed=7):
    codes,uni=pd.factorize(cl); k=len(uni)
    s=np.bincount(codes,weights=d,minlength=k); c=np.bincount(codes,minlength=k).astype(float)
    rng=np.random.default_rng(seed); idx=rng.integers(0,k,(n,k))
    m=s[idx].sum(1)/c[idx].sum(1); return float(d.mean()),float(np.percentile(m,2.5)),float(np.percentile(m,97.5))
e=pd.read_parquet(ROOT/"artifacts/predictions/BB-E59.parquet")
parts=e.event_id.str.split("_",expand=True); e["game"]=parts[0]; e["pl"]=parts[1]
e["date"]=pd.to_datetime(e.event_time,utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
y=e.y.to_numpy()
L={c[3:]:ll(y,e[c].to_numpy()) for c in e.columns if c.startswith("p__")}
res={"n":len(e),"mean_ll":{k:float(v.mean()) for k,v in L.items()},"drop":{}}
for k in ["drop_STATUS","drop_ROLE","drop_VAC","drop_EB","drop_REST","drop_WORK","drop_START","drop_OPP","drop_SCRIPT","drop_STATUS+EB","noreport"]:
    d=L[k]-L["full"]; res["drop"][k]={c:cboot(d,e[c].to_numpy()) for c in ("date","game","pl")}
d=L["base"]-L["add_STATUS"]; res["base_minus_addSTATUS"]=cboot(d,e.game.to_numpy())
res["per_season_drop"]={k:{int(s):float((L[k]-L['full'])[e.season==s].mean()) for s in (2025,2026,2027)} for k in ["drop_STATUS","drop_ROLE","drop_VAC","drop_EB","drop_REST"]}
json.dump(res,open(OUT/"e59_rescore.json","w"),indent=1)
for k,v in res["drop"].items(): print(k,{c:tuple(round(x,4) for x in t) for c,t in v.items()})
print(res["mean_ll"]["full"],res["mean_ll"]["noreport"],res["per_season_drop"])
