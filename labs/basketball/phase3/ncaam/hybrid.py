"""Phase I full-feature logit/ridge (BB-E06/E07 feature set) with the filter margin added as a feature (ablation: does the
state-space signal carry information the Phase I features lack?). Walk-forward exactly like Phase I."""
import numpy as np
import pandas as pd
from labs.basketball import common as C
from labs.basketball.exp_ncaam import frame, FULL
from labs.basketball.phase3.ncaam import data as D


def build(sigtag="kf", seasons=(2020, 2021, 2022), val_only=True):
    g = frame()
    s = pd.read_parquet(D.P3 / f"sig_{sigtag}.parquet")[["game_id", "mu", "v"]].rename(columns={"mu": "kf_mu", "v": "kf_v"})
    g = g.merge(s, on="game_id", how="left")
    g["kf_x_early"] = g.kf_mu * g.early
    feats = FULL + ["kf_mu", "kf_x_early"]
    split = {**C.NCAAM_SPLIT}
    specs = {"phase1_logit": (C.logit, FULL), "hybrid_logit": (C.logit, feats)}
    w = C.walk_forward(g, specs, "home_win", split, val_only, binary=True)
    return w
