"""Audit BB-E64: independent energy-score implementation (all-pairs U-statistic, new seed) on a 1-in-4 subsample of season 2025,
reusing only the lab's sampling helpers (margins, rand_u, draw, uniforms)."""
import json, numpy as np
from scipy.stats import norm
from apex import ROOT
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase4.player import common as C, perf_engine as E, copula4 as K
f=E.load(); f["pts3"]=f["pts"]-3*f["fg3m"]; keep=one_row_per_player(f); pl=f.played.to_numpy()==1
s=2025; rng=np.random.default_rng(987)
ev=(f.season==s).to_numpy()&keep&pl
sub=np.flatnonzero(ev)[::4]; ev2=np.zeros(len(f),bool); ev2[sub]=True
trd=((f.season>=s-2)&(f.season<s)).to_numpy()&pl&keep
grp=f.grp.to_numpy(int)
scale=np.array([f[st][(f.season>=2017)&(f.season<2023)&pl].std() for st in K.ST4])
pm_all={st:K.margins(f,ev2,s,[st])[st] for st in set(K.ST4+K.ST4S)}; pm_tr={st:K.margins(f,trd,s,[st])[st] for st in set(K.ST4+K.ST4S)}
out={}
for name,(kind,stats) in {"indep":("indep",K.ST4),"gauss":("gauss",K.ST4),"s_indep":("indep",K.ST4S),"s_gauss":("gauss",K.ST4S)}.items():
    y_tr=np.column_stack([f[st].to_numpy(float)[trd] for st in stats]); tr_u=np.column_stack([K.rand_u(y_tr[:,j],pm_tr[st],rng) for j,st in enumerate(stats)])
    R={"global":np.corrcoef(norm.ppf(tr_u).T),"grp":{}}
    U=K.uniforms(kind,ev2.sum(),grp[ev2],tr_u,grp[trd],R,None,rng)
    x=K.draw({st:pm_all[st] for st in stats},U,stats).astype(float)
    y=np.column_stack([f[st].to_numpy(float)[ev2] for st in stats])
    if stats is K.ST4S:
        x[:,:,0]+=3*x[:,:,3]; y[:,0]+=3*y[:,3]
    xs=x/scale; ys=y/scale; S=xs.shape[1]
    t1=np.linalg.norm(xs-ys[:,None,:],axis=2).mean(1)
    t2=np.zeros(len(xs))
    for a in range(0,len(xs),500):
        b=xs[a:a+500]; d=np.linalg.norm(b[:,:,None,:]-b[:,None,:,:],axis=3); t2[a:a+500]=d.sum((1,2))/(S*(S-1))
    es=t1-0.5*t2; out[name]=float(es.mean()); print(name,out[name],flush=True)
out["rel_s_gauss_vs_indep_pct"]=100*(out["s_gauss"]/out["indep"]-1); out["rel_gauss_vs_indep_pct"]=100*(out["gauss"]/out["indep"]-1); out["rel_s_indep_vs_indep_pct"]=100*(out["s_indep"]/out["indep"]-1)
json.dump(out,open(ROOT/"labs/audit/phase4_nba_player/e64_es_indep.json","w"),indent=1); print(out)
