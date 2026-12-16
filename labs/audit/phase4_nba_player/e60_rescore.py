"""Audit BB-E60: own conditional/unconditional quantile CRPS from saved quantiles (qc,qu) and truth; clusters date/game/player; ridge-vs-gbm; config parity."""
import json, numpy as np, pandas as pd
from apex import ROOT
from labs.basketball.phase4.player import common as C
OUT=ROOT/"labs/audit/phase4_nba_player"
L9=np.array([.025,.05,.1,.25,.5,.75,.9,.95,.975])
def qloss(y,q,lv=L9):
    w=np.diff(np.concatenate([[0],(lv[1:]+lv[:-1])/2,[1]]))
    r=y[:,None]-q; return 2*(np.maximum(lv*r,(lv-1)*r)*w).sum(1)
def cboot(d,cl,n=2000):
    codes,uni=pd.factorize(cl); k=len(uni); s=np.bincount(codes,weights=d); c=np.bincount(codes).astype(float)
    r=np.random.default_rng(7).integers(0,k,(n,k)); m=s[r].sum(1)/c[r].sum(1)
    return [float(d.mean()),float(np.percentile(m,2.5)),float(np.percentile(m,97.5))]
f=C.load(); ch=json.load(open(C.OUT/"frozen_min.json")); y=f["min"].to_numpy(float)
def get(name,kind):
    a=[np.load(C.OUT/f"min_test_{name}_{kind}_{ch[f'{name}|{kind}']}_{s}.npz") for s in C.TEST]
    return {k:np.concatenate([x[k] for x in a]) for k in ("idx","cond","unc","qc","qu")}
R={}; ref=get("full","gbm"); idx=ref["idx"]; yt=y[idx]; played=yt>0
gm=f.game_id.to_numpy()[idx]; pl=f.athlete_id.to_numpy()[idx]; date=f.date.to_numpy()[idx]
res={"n":len(idx),"n_played":int(played.sum())}
for name,kind in [("full","gbm"),("full","ridge"),("drop_VAC","gbm"),("drop_ROLE","gbm"),("drop_STATUS","gbm"),("noreport","gbm"),("base","gbm"),("drop_REST","gbm"),("drop_START","gbm"),("drop_OPP","gbm")]:
    try: a=get(name,kind)
    except Exception as e: print(name,kind,e); continue
    assert (a["idx"]==idx).all()
    own_c=np.full(len(idx),np.nan); own_c[played]=qloss(yt[played],a["qc"][played].astype(float))
    own_u=qloss(yt,a["qu"].astype(float))
    R[f"{name}|{kind}"]=(own_c,own_u,a["cond"],a["unc"])
    res[f"{name}|{kind}"]={"own_cond":float(np.nanmean(own_c)),"lab_cond":float(np.nanmean(a["cond"])),"own_unc":float(own_u.mean()),"lab_unc":float(a["unc"].mean()),"cfg":ch[f"{name}|{kind}"]}
res["diffs"]={}
base=R["full|gbm"]
for k,v in R.items():
    if k=="full|gbm": continue
    d=(v[0]-base[0])[played]; du=v[1]-base[1]
    res["diffs"][k]={"cond":{c:cboot(d,a[played]) for c,a in (("date",date),("game",gm),("pl",pl))},"unc_game":cboot(du,gm)}
# coverage of conditional 80% interval, by quantile level of qc
qc=ref["qc"].astype(float)
res["cov_by_level"]={str(l):float((yt[played]<=qc[played][:,i]).mean()) for i,l in enumerate(L9)}
# ridge config parity: val selections
res["val_min_full"]=json.load(open(C.OUT/"val_min.json"))["full|gbm"],json.load(open(C.OUT/"val_min.json"))["full|ridge"]
json.dump(res,open(OUT/"e60_rescore.json","w"),indent=1)
for k,v in res.items():
    if k not in("diffs",): print(k,v)
for k,v in res["diffs"].items(): print(k,{c:[round(x,4) for x in t] for c,t in v["cond"].items()},[round(x,4) for x in v["unc_game"]])
