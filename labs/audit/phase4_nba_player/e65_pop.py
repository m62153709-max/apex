"""Audit BB-E65/E59: population-selection leak (rows exist because they are on the 1h report) and horizon rescoring; Out-clamp check."""
import json, numpy as np, pandas as pd
from apex import ROOT
from labs.basketball.phase4.player import common as C
from labs.audit.phase4_nba_player.e59_rescore import ll, cboot
OUT=ROOT/"labs/audit/phase4_nba_player"
f=C.load(); t=f[f.season.isin(C.TEST)].reset_index(drop=True)
e59=pd.read_parquet(ROOT/"artifacts/predictions/BB-E59.parquet"); e65=pd.read_parquet(ROOT/"artifacts/predictions/BB-E65.parquet")
assert (e59.event_id.values==e65.event_id.values).all()
y=e65.y.to_numpy(); gm=e65.event_id.str.split("_").str[0].to_numpy()
date=pd.to_datetime(e65.event_time,utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").to_numpy()
pl=e65.event_id.str.split("_").str[1].to_numpy()
# duplicates in t vs e? (e dedup on event_id; t row order equal because counts equal)
assert len(t)==len(e65)
z=(t.share10==0).to_numpy(); hist=(t.n==0).to_numpy()
res={"n":len(y),"share10_zero_frac":float(z.mean()),"play_rate_zero":float(y[z].mean()),"status_among_zero":t[z].status.value_counts(normalize=True).round(3).to_dict()}
H={h:ll(y,e65[f"p__h{h}"].to_numpy()) for h in (1,3,6,12,24,36)}
H["noreport"]=ll(y,e59.p__noreport.to_numpy()); H["full"]=ll(y,e59.p__full.to_numpy())
res["mean"]={str(k):float(v.mean()) for k,v in H.items()}
res["mean_share10_pos"]={str(k):float(v[~z].mean()) for k,v in H.items()}
res["mean_share10_zero"]={str(k):float(v[z].mean()) for k,v in H.items()}
res["h1_equals_full_maxabs"]=float(np.abs(e65.p__h1.to_numpy()-e59.p__full.to_numpy()).max())
res["diff_vs_h1"]={}
for h in (3,6,12,24,36):
    d=H[h]-H[1]; res["diff_vs_h1"][str(h)]={c:cboot(d,a) for c,a in (("date",date),("game",gm),("pl",pl))}
    d2=(H[h]-H[1])[~z]; res["diff_vs_h1"][str(h)]["share10_pos_only_game"]=cboot(d2,gm[~z])
# 24h->1h and submitted
sub=t.submitted.to_numpy(); res["submitted_h1_by_season"]={int(s):float(t.submitted[t.season==s].mean()) for s in C.TEST}
# Out clamp: P(play | status Out) at 1h; and at 24h status (horizon frame)
for h in (24,12,6,3):
    fr=pd.read_parquet(C.PROCESSED/"basketball"/"phase2"/f"research_frame_h{h}.parquet") if h in (6,24) else pd.read_parquet(C.OUT/f"frame_h{h}.parquet")
    fr=fr[fr.season.isin(C.TEST)].drop_duplicates(["game_id","athlete_id"])
    o=fr[fr.status==1]; res[f"out_play_rate_h{h}"]={"n":len(o),"play_rate":float(o.played.mean()),"clamp_loss_per_play":float(-np.log(0.01))}
    res[f"submitted_h{h}"]=float(fr.submitted.mean())
    res[f"status_dist_h{h}"]=fr.status.value_counts(normalize=True).round(3).to_dict()
# who has a report at 24h: players present at h24 frame vs h1 population
fr24=pd.read_parquet(C.PROCESSED/"basketball"/"phase2"/"research_frame_h24.parquet"); fr24=fr24[fr24.season.isin(C.TEST)].drop_duplicates(["game_id","athlete_id"])
k=["game_id","athlete_id"]; m=t[k+["status","played","submitted","share10"]].drop_duplicates(k).merge(fr24[k+["status","submitted","played"]],on=k,how="left",suffixes=("","24"))
res["rows_in_h1_pop_missing_in_h24_pop"]=float(m.status24.isna().mean())
res["of_missing_share10_zero"]=float((m[m.status24.isna()].share10==0).mean())
res["of_missing_play_rate"]=float(m[m.status24.isna()].played.mean())
res["h24_team_submitted_vs_player_play_rate"]={str(s):float(v) for s,v in m.groupby("submitted24").played.mean().items()}
res["h1_status_by_h24_submitted"]={str(s):float((v==0).mean()) for s,v in m.groupby("submitted24").status}
json.dump(res,open(OUT/"e65_pop.json","w"),indent=1,default=str)
print(json.dumps({k:v for k,v in res.items() if k not in ("diff_vs_h1",)},indent=0,default=str)[:3500]); 
for h,v in res["diff_vs_h1"].items(): print(h,{c:tuple(round(x,4) for x in t_) for c,t_ in v.items()})
