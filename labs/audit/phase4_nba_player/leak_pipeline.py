"""Audit: (1) future-outcome perturbation of the whole participation feature pipeline (F.build+prepare+Kalman+workload+EB);
(2) own-status flip: which columns of a player's OWN row change when only his own report status is changed.
uv run python -m apex.resources run --name audit-nba4 -- uv run python -m labs.audit.phase4_nba_player.leak_pipeline"""
import json, numpy as np, pandas as pd
from apex import ROOT
from labs.basketball.phase2 import research as R, pipeline as P
from labs.basketball.phase3.minutes import data as D, features as FE, play as PL
from labs.basketball.phase4.player import common as C
OUT = ROOT/"labs/audit/phase4_nba_player"
g0,p0,inj = R.base_data()
def pipe(g,p,status):
    f = P.frame(g,p,status,first_season=2015).reset_index(drop=True)
    q = p.merge(g[["game_id","tip","date_et"]], on="game_id")
    q["day"] = pd.to_datetime(q.date_et).map(pd.Timestamp.toordinal)
    log = q[["game_id","athlete_id","team_id","minutes","starter","tip","day"]].sort_values(["athlete_id","tip"])
    ks = D.kalman_states(log, FE.KF["q"], FE.KF["r"], FE.KF["kappa"], FE.KF["clip"])
    f = pd.concat([f, D.attach_kalman(f, ks, FE.KF["q"], FE.KF["kappa"]).reindex(f.index)], axis=1)
    f = pd.concat([f, D.workload(f, log)], axis=1)
    f["absm"] = f.exp_margin.abs()
    e = PL.eb_features(f)
    for c in e.columns:
        if c not in f.columns: f[c] = e[c].to_numpy()
    f["team_qmin_oth"] = f.team_qmin - f.em1*f.q_prior
    ebc = e[[f"eb_c{c}" for c in range(6)]].to_numpy(); f["eb_c"] = ebc[np.arange(len(f)), f.status.to_numpy(int)]
    return f
st = P.status_for(inj,g0,1)
base = pipe(g0,p0,st).drop_duplicates(["game_id","athlete_id"])
cached = C.load().drop_duplicates(["game_id","athlete_id"])
k=["game_id","athlete_id"]
cols = [c for g in C.GROUPS.values() for c in g]
m = base[k+cols].merge(cached[k+cols], on=k, suffixes=("","_c"))
res={"rebuild_rows":len(base),"cached_rows":len(cached),"merged":len(m),
     "rebuild_vs_cached_max_abs":{c:float(np.nanmax(np.abs(m[c].to_numpy(float)-m[c+"_c"].to_numpy(float)))) for c in cols}}
print("rebuild sanity max", max(res["rebuild_vs_cached_max_abs"].values()),flush=True)
# (1) future perturbation
T = pd.Timestamp("2025-01-01T00:00Z")
rng=np.random.default_rng(3)
g1=g0.copy(); late=(g1.tip>T).to_numpy()
ids=np.flatnonzero(late&g1.completed.to_numpy())
for c in ["home_score","away_score","poss"]:
    v=g1[c].to_numpy(float).copy(); v[ids]=v[rng.permutation(ids)]; g1[c]=v
pt = p0.merge(g0[["game_id","tip"]],on="game_id",how="left"); lp=np.flatnonzero((pt.tip>T).to_numpy())
p1=p0.copy()
num=[c for c in ["minutes","starter","pts","reb","ast","fg3a","fg3m","field_goals_attempted","free_throws_attempted","turnovers"] if c in p1.columns]
perm=rng.permutation(lp)
for c in num: v=p1[c].to_numpy().copy(); v[lp]=v[perm]; p1[c]=v
pert=pipe(g1,p1,st).drop_duplicates(["game_id","athlete_id"])
early=base[pd.to_datetime(base.tip,utc=True)<T-pd.Timedelta(days=1)]
mm=early[k+cols].merge(pert[k+cols],on=k,suffixes=("","_p"))
res["future_perturb"]={"early_rows":len(early),"matched":len(mm),"max_abs_diff":{c:float(np.nanmax(np.abs(mm[c].to_numpy(float)-mm[c+"_p"].to_numpy(float)))) for c in cols}}
# late rows must change (power)
late_rows=base[pd.to_datetime(base.tip,utc=True)>T+pd.Timedelta(days=30)]
ml=late_rows[k+cols].merge(pert[k+cols],on=k,suffixes=("","_p"))
res["future_perturb"]["late_changed_frac"]={c:float((np.abs(ml[c].to_numpy(float)-ml[c+"_p"].to_numpy(float))>1e-6).mean()) for c in cols}
print("future max abs", max(res["future_perturb"]["max_abs_diff"].values()),flush=True)
# (2) own-status flip
st2={}; chosen={}
names=pd.read_parquet  # placeholder
gt=dict(zip(g0.game_id.astype(int),g0.tip))
for key,(sub,listed) in st.items():
    if not listed or gt.get(key[0],pd.Timestamp("2000-01-01",tz="UTC"))<pd.Timestamp("2026-11-15T00:00Z"): st2[key]=(sub,listed); continue
    n=sorted(listed)[hash(str(key))%len(listed)] if False else sorted(listed)[int(rng.integers(len(listed)))]
    new=dict(listed); new[n]="Out" if listed[n]!="Out" else "Available"
    st2[key]=(sub,new); chosen[key]=n
flip=pipe(g0,p0,st2).drop_duplicates(["game_id","athlete_id"])
nm=dict(zip(p0.athlete_id,p0.athlete_display_name.map(__import__("labs.basketball.nba_features",fromlist=["x"]).norm_name)))
base["_n"]=base.athlete_id.map(nm); flip["_n"]=flip.athlete_id.map(nm)
base["_ck"]=list(zip(base.game_id.astype(int),base.team_id.astype(int))); 
sel=[chosen.get(kk)==n for kk,n in zip(base._ck,base._n)]
bs=base[np.array(sel)]
fm=bs[k+cols].merge(flip[k+cols],on=k,suffixes=("","_f"))
res["own_flip"]={"rows":len(fm),"changed_frac_own_row":{c:float((np.abs(fm[c].to_numpy(float)-fm[c+"_f"].to_numpy(float))>1e-3*(1+np.abs(fm[c].to_numpy(float)))).mean()) for c in cols}}
grp_of={c:gname for gname,cs in C.GROUPS.items() for c in cs}
res["own_flip"]["changed_by_group"]={c:(grp_of[c],v) for c,v in res["own_flip"]["changed_frac_own_row"].items() if v>0}
print(res["own_flip"]["changed_by_group"],flush=True)
json.dump(res,open(OUT/"leak_pipeline.json","w"),indent=1)
