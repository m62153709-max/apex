"""Audit BB-E63: own quantile CRPS from saved quantiles; ratio vs NB baseline with game/date/player clusters; coverage by level;
integer-quantile NB baseline (pinball-optimal for discrete y) vs the continuity-corrected baseline used by the lab."""
import json, numpy as np, pandas as pd
from apex import ROOT
from labs.basketball.phase2 import models as M
from labs.basketball.phase3.perf import evalu as V
from labs.basketball.phase4.player import common as C, perf_engine as E
OUT=ROOT/"labs/audit/phase4_nba_player"
L9=np.array([.025,.05,.1,.25,.5,.75,.9,.95,.975])
def qloss(y,q):
    w=np.diff(np.concatenate([[0],(L9[1:]+L9[:-1])/2,[1]])); r=y[:,None]-q
    return 2*(np.maximum(L9*r,(L9-1)*r)*w).sum(1)
def rel_boot(a,b,cl,n=2000):
    """relative change mean(a)/mean(b)-1 with cluster bootstrap"""
    codes,uni=pd.factorize(cl); k=len(uni)
    sa=np.bincount(codes,weights=a,minlength=k); sb=np.bincount(codes,weights=b,minlength=k)
    r=np.random.default_rng(5).integers(0,k,(n,k)); v=sa[r].sum(1)/sb[r].sum(1)-1
    return [float(a.mean()/b.mean()-1),float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
def intq(pm):
    cdf=np.cumsum(pm,1); return np.stack([(cdf<t).sum(1).clip(0,pm.shape[1]-1).astype(float) for t in L9],1)
f=E.load(); res={}
for stat in ["pts","reb","ast","fg3m"]:
    a=[np.load(C.OUT/f"gamqr_test_{stat}_{s}.npz",allow_pickle=True) for s in C.TEST]
    cat=lambda k: np.concatenate([x[k] for x in a])
    idx=cat("idx"); y=cat("y"); gm=f.game_id.to_numpy()[idx]; pl=f.athlete_id.to_numpy()[idx]; dt=pd.to_datetime(f.tip.to_numpy()[idx],utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d").to_numpy()
    Q={"base":cat("q_base"),"aqr":cat("q_aqr_30.0"),"gam":cat("q_gam_3.0"),"xgbq":cat("q_xgbq"),"p2":cat("q_p2")}
    # integer-quantile baseline from rates files
    mu=[];phi=[]
    for s in C.TEST:
        r=np.load(C.OUT/f"rates_{stat}_{s}.npz"); ii=np.load(C.OUT/f"gamqr_test_{stat}_{s}.npz",allow_pickle=True)["idx"]
        mu.append(r["rate"].astype(float)[ii]*f["min"].to_numpy(float)[ii]); phi.append(r["phi"].astype(float)[ii])
    mu=np.concatenate(mu); phi=np.concatenate(phi); pm=V.nb_pmf(mu,phi,M.KMAX[stat]); Q["base_int"]=intq(pm)
    ok=~np.isnan(Q["p2"]).any(1)
    L={k:qloss(y,v) for k,v in Q.items()}
    lab_base=np.concatenate([x["base_q"] for x in a]); lab_aqr=np.concatenate([x["aqr_30.0"] for x in a])
    out={"n":len(y),"own_mean":{k:float(v.mean()) for k,v in L.items()},"lab_base":float(lab_base.mean()),"lab_aqr":float(lab_aqr.mean()),
         "max_abs_own_vs_lab_base":float(np.abs(L["base"]-lab_base).max())}
    out["rel"]={}
    for k in ("aqr","gam","xgbq","base_int"):
        out["rel"][k]={c:rel_boot(L[k],L["base"],cl) for c,cl in (("game",gm),("date",dt),("player",pl))}
        out["rel"][k]["block40"]=rel_boot(L[k][:len(y)//40*40].reshape(-1,40).sum(1),L["base"][:len(y)//40*40].reshape(-1,40).sum(1),np.arange(len(y)//40))
    out["rel"]["aqr_vs_base_int"]={c:rel_boot(L["aqr"],L["base_int"],cl) for c,cl in (("game",gm),("date",dt),("player",pl))}
    out["rel"]["gam_vs_base_int"]={c:rel_boot(L["gam"],L["base_int"],cl) for c,cl in (("game",gm),("date",dt),("player",pl))}
    out["rel"]["p2_vs_base"]=rel_boot(L["p2"][ok],L["base"][ok],gm[ok])
    out["cov_by_level"]={k:[float((y<=Q[k][:,i]).mean()) for i in range(9)] for k in ("base","aqr","gam","base_int")}
    out["by_season"]={int(s):float(L["aqr"][np.concatenate([np.full(len(x["idx"]),s) for x,s in zip(a,C.TEST)])==s].mean()/L["base"][np.concatenate([np.full(len(x["idx"]),s) for x,s in zip(a,C.TEST)])==s].mean()-1) for s in C.TEST}
    res[stat]=out
    print(stat,{k:round(v,4) for k,v in out["own_mean"].items()},"rel aqr",[round(x*100,3) for x in out["rel"]["aqr"]["game"]],"date",[round(x*100,3) for x in out["rel"]["aqr"]["date"]],"pl",[round(x*100,3) for x in out["rel"]["aqr"]["player"]],"b40",[round(x*100,3) for x in out["rel"]["aqr"]["block40"]])
    print("  base_int vs base",[round(x*100,3) for x in out["rel"]["base_int"]["game"]],"aqr vs base_int",[round(x*100,3) for x in out["rel"]["aqr_vs_base_int"]["game"]],"gam vs base_int",[round(x*100,3) for x in out["rel"]["gam_vs_base_int"]["game"]],"seasons",out["by_season"],flush=True)
    print("  cov base",[round(v,3) for v in out["cov_by_level"]["base"]],"aqr",[round(v,3) for v in out["cov_by_level"]["aqr"]])
json.dump(res,open(OUT/"e63_rescore.json","w"),indent=1)

# --- integerised challengers (fairness): round AQR / GAM quantiles to the nearest integer, compare with integer baseline
res2={}
for stat in ["pts","reb","ast","fg3m"]:
    a=[np.load(C.OUT/f"gamqr_test_{stat}_{s}.npz",allow_pickle=True) for s in C.TEST]
    cat=lambda k: np.concatenate([x[k] for x in a])
    idx=cat("idx"); y=cat("y"); gm=f.game_id.to_numpy()[idx]
    mu=np.concatenate([np.load(C.OUT/f"rates_{stat}_{s}.npz")["rate"].astype(float)[np.load(C.OUT/f"gamqr_test_{stat}_{s}.npz",allow_pickle=True)["idx"]]*f["min"].to_numpy(float)[np.load(C.OUT/f"gamqr_test_{stat}_{s}.npz",allow_pickle=True)["idx"]] for s in C.TEST])
    phi=np.concatenate([np.load(C.OUT/f"rates_{stat}_{s}.npz")["phi"].astype(float)[np.load(C.OUT/f"gamqr_test_{stat}_{s}.npz",allow_pickle=True)["idx"]] for s in C.TEST])
    bi=qloss(y,intq(V.nb_pmf(mu,phi,M.KMAX[stat])))
    ar=qloss(y,np.rint(cat("q_aqr_30.0"))); cl=qloss(y,np.ceil(cat("q_aqr_30.0")-0.5)); gr=qloss(y,np.rint(cat("q_gam_3.0")))
    res2[stat]={"aqr_rounded_vs_base_int":rel_boot(ar,bi,gm),"gam_rounded_vs_base_int":rel_boot(gr,bi,gm),"means":{"base_int":float(bi.mean()),"aqr_round":float(ar.mean()),"aqr_raw":float(qloss(y,cat("q_aqr_30.0")).mean())}}
    print(stat,res2[stat],flush=True)
json.dump(res2,open(OUT/"e63_rounded.json","w"),indent=1)
