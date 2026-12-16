"""Audit BB-E59: refit the full boosted learner (config frozen C), reproduce saved p__full, then SHUFFLE each group's columns jointly across rows of the
same date in the test season (model fitted on real data) and compare with the lab's removal numbers. n_jobs=1.
uv run python -m apex.resources run --name audit-nba4 -- uv run python -m labs.audit.phase4_nba_player.e59_shuffle"""
import json, numpy as np, pandas as pd
from xgboost import XGBClassifier
from apex import ROOT, SEED
from labs.basketball.phase4.player import common as C
OUT=ROOT/"labs/audit/phase4_nba_player"
f=C.load(); cols=C.cols_of(C.ALL); X=f[cols].to_numpy(np.float32); y=f.played.to_numpy(); st=f.status.to_numpy()
ci={c:i for i,c in enumerate(cols)}
def ll(y,p): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
rng=np.random.default_rng(11)
G={"STATUS":C.cols_of(["STATUS","EBC"]),"ROLE":C.GROUPS["ROLE"],"VAC":C.GROUPS["VAC"],"EB":C.GROUPS["EB"],"REST":C.GROUPS["REST"]}
res={"real":[],**{g:[] for g in G}}; ys=[]; ds=[]
saved=pd.read_parquet(ROOT/"artifacts/predictions/BB-E59.parquet")
for s in C.TEST:
    tr=((f.season>=2019)&(f.season<s)).to_numpy(); te=(f.season==s).to_numpy()
    m=XGBClassifier(min_child_weight=50,subsample=0.8,colsample_bytree=0.8,reg_lambda=5.0,n_jobs=1,random_state=SEED,tree_method="hist",**C.CFG_CLF["C"]).fit(X[tr],y[tr])
    idx=np.flatnonzero(te); date=f.date.to_numpy()[idx]
    def pred(Xt):
        p=m.predict_proba(Xt)[:,1]; return np.where(st[idx]==1,np.minimum(p,0.01),p)
    Xt=X[idx]; p0=pred(Xt); res["real"].append(ll(y[idx],p0)); ys.append(y[idx]); ds.append(date)
    perm=np.arange(len(idx))
    for d in np.unique(date):
        ii=np.flatnonzero(date==d); perm[ii]=ii[rng.permutation(len(ii))]
    for g,cs in G.items():
        Xs=Xt.copy(); j=[ci[c] for c in cs]; Xs[:,j]=Xt[perm][:,j]
        res[g].append(ll(y[idx],pred(Xs)))
    print(s,"done",flush=True)
R={k:np.concatenate(v) for k,v in res.items()}; D=np.concatenate(ds)
sv=saved[saved.season.isin(C.TEST)].drop_duplicates("event_id")
out={"real_mean":float(R["real"].mean()),"saved_full_mean":float(ll(sv.y.to_numpy(),sv.p__full.to_numpy()).mean())}
codes,uni=pd.factorize(D)
def cb(d,n=2000):
    s_=np.bincount(codes,weights=d); c=np.bincount(codes).astype(float); r=np.random.default_rng(1).integers(0,len(uni),(n,len(uni)))
    mm=s_[r].sum(1)/c[r].sum(1); return [float(d.mean()),float(np.percentile(mm,2.5)),float(np.percentile(mm,97.5))]
for g in G: out[f"shuffle_{g}"]=cb(R[g]-R["real"])
json.dump(out,open(OUT/"e59_shuffle.json","w"),indent=1); print(out)
