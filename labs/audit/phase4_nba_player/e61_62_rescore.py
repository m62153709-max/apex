"""Audit BB-E61/E62: own discrete CRPS from saved pmfs; clusters; selected (decay,k) per stat/season/variant from test npz; all-stat adjT1 deltas from npz crps."""
import json, glob, numpy as np, pandas as pd
from apex import ROOT
from labs.basketball.phase4.player import common as C, perf_engine as E
OUT=ROOT/"labs/audit/phase4_nba_player"
def crps_pmf(y,pm):
    cdf=np.cumsum(pm,1); k=np.arange(pm.shape[1])[None,:]; ind=(k>=np.minimum(y,pm.shape[1]-1)[:,None]).astype(float); return ((cdf-ind)**2).sum(1)
def cb(d,cl,n=2000):
    codes,uni=pd.factorize(cl); k=len(uni); s=np.bincount(codes,weights=d); c=np.bincount(codes).astype(float)
    r=np.random.default_rng(3).integers(0,k,(n,k)); m=s[r].sum(1)/c[r].sum(1); return [float(d.mean()),float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
f=E.load(); res={}
for id_,cols in (("BB-E61",["base_old","base_new"]),("BB-E62",["base_new","adjT1","adjPR1500","ctxPR1500"])):
    e=pd.read_parquet(ROOT/f"artifacts/predictions/{id_}.parquet"); y=e.y.to_numpy(float); gm=e.event_id.str.split("_").str[0].to_numpy(); pl=e.event_id.str.split("_").str[1].to_numpy()
    dt=pd.to_datetime(e.event_time,utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").to_numpy()
    P={c:np.stack(e[f"pmf__{c}"].to_numpy()) for c in cols}; L={c:crps_pmf(y,P[c]) for c in cols}
    res[id_]={"mean":{c:float(L[c].mean()) for c in cols},"max_pmf_diff_old_new":float(np.abs(P[cols[0]]-P[cols[-1]]).max()) if id_=="BB-E61" else None}
    for c in cols[1:]:
        res[id_][f"{c}_minus_{cols[0]}"]={cl:cb(L[c]-L[cols[0]],a) for cl,a in (("game",gm),("date",dt),("pl",pl))}
        res[id_][f"{c}_minus_{cols[0]}"]["rel_pct"]=100*float((L[c]-L[cols[0]]).mean()/L[cols[0]].mean())
    print(id_,res[id_]["mean"],{k:[round(x,5) for x in v["game"]]+[round(v["rel_pct"],3)] for k,v in res[id_].items() if isinstance(v,dict) and "game" in v})
# all stats from npz: selected dk and crps diff vs base_new
res["dk"]={}; res["allstat_vs_base_new"]={}
for stat in E.STATS:
    for name in ["base_old","base_new","adjT1","adjPR1500","ctxPR1500"]:
        a=[np.load(C.OUT/f"perf_test_{stat}_{name}_{s}.npz",allow_pickle=True) for s in C.TEST]
        res["dk"][f"{stat}|{name}"]=[a_["dk"].tolist() for a_ in a]
    b=[np.load(C.OUT/f"perf_test_{stat}_base_new_{s}.npz",allow_pickle=True) for s in C.TEST]; bc=np.concatenate([x["crps"] for x in b]); gm=np.concatenate([x["game"] for x in b]); pl=np.concatenate([x["athlete"] for x in b])
    res["allstat_vs_base_new"][stat]={"base_new_crps":float(bc.mean())}
    for name in ["base_old","adjT1","adjPR1500","ctxPR1500"]:
        a=[np.load(C.OUT/f"perf_test_{stat}_{name}_{s}.npz",allow_pickle=True) for s in C.TEST]; c=np.concatenate([x["crps"] for x in a])
        res["allstat_vs_base_new"][stat][name]={"pct":100*float((c-bc).mean()/bc.mean()),"game":cb(c-bc,gm),"pl":cb(c-bc,pl)}
    print(stat,{k:(round(v["pct"],3),[round(x,5) for x in v["game"]],[round(x,5) for x in v["pl"]]) for k,v in res["allstat_vs_base_new"][stat].items() if isinstance(v,dict)},flush=True)
    print("  dk",{n:res["dk"][f"{stat}|{n}"] for n in ["base_old","base_new"]})
json.dump(res,open(OUT/"e61_62_rescore.json","w"),indent=1)
