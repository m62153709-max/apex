"""Audit: rerun the frozen gamqr (current file) for pts 2025 and compare with the saved test npz. Writes into a scratch dir (lab data untouched)."""
import os, shutil, json, numpy as np
from pathlib import Path
from apex import ROOT
from labs.basketball.phase4.player import common as C, gamqr as G
scr=ROOT/"labs/audit/phase4_nba_player/scratch_gq"; scr.mkdir(exist_ok=True)
for fn in ["frozen_gamqr.json","rates_pts_2025.npz"]:
    d=scr/fn
    if not d.exists(): os.symlink(C.OUT/fn,d)
orig=C.OUT; C.OUT=scr; G.C.OUT=scr
G.STATS=["pts"]
G.run.__globals__["STATS"]=["pts"]
# restrict seasons: monkeypatch C.TEST
C.TEST=[2025]
G.run("test")
a=np.load(scr/"gamqr_test_pts_2025.npz",allow_pickle=True); b=np.load(orig/"gamqr_test_pts_2025.npz",allow_pickle=True)
out={k:float(np.nanmax(np.abs(a[k].astype(float)-b[k].astype(float)))) for k in ["idx","y","q_base","q_aqr_30.0","q_gam_3.0","q_xgbq","base_crps"] if a[k].shape==b[k].shape}
out["p2_nan_same"]=bool((np.isnan(a["q_p2"])==np.isnan(b["q_p2"])).all()) if a["q_p2"].shape==b["q_p2"].shape else False
json.dump(out,open(ROOT/"labs/audit/phase4_nba_player/gamqr_rerun.json","w"),indent=1); print(out)
