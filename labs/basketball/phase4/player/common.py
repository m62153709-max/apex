"""Phase IV player workstream: shared data, information-source groups, boosted learners, paired bootstrap.
Seasons: validation 2023-24, test 2025-27 (all previously examined, i.e. 'seen'; no untouched player-level data exist)."""
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from apex import PROCESSED, SEED
from apex.metrics import paired_bootstrap
from labs.basketball.phase3.minutes import features as FE, play as PL
from labs.basketball.phase3.minutes.play_val import eb_cached

OUT = PROCESSED / "basketball_p4" / "player"
OUT.mkdir(parents=True, exist_ok=True)
VAL, TEST = [2023, 2024], [2025, 2026, 2027]

GROUPS = {
    # STATUS = own report and everything indexed by the player's own status: status one-hot, team submitted flag and own minutes rank under the
    # status-based availability prior (rank). team_qmin_oth = teammates' expected minutes (Phase II team_qmin minus the player's own em1*q_prior).
    "STATUS": ["st1", "st2", "st3", "st4", "st5", "submitted", "rank"],
    "EBC": ["eb_c"],                                    # shrunken rate of the player's own status class (needs STATUS to be meaningful)
    "EB": ["eb_list", "eb_b2b", "eb_team_q", "prev_played", "prev_listed"],      # status-free hierarchical history rates
    "VAC": ["vac", "newvac", "opp_vac", "vac_use", "newvac_use", "pos_newvac", "opp_newvac", "team_qmin_oth"],   # teammate/opponent vacated minutes
    "REST": ["rest", "opp_rest", "b2b", "days_since", "team_gp"],
    "WORK": ["w3", "w7", "g7", "miss"],
    "ROLE": ["share3", "share10", "em0", "em2", "em4", "last_min", "kf_m", "kf_P", "min_sd", "n", "season_n", "new_team"],
    "START": ["st_ew", "last_st"],
    "OPP": ["opp_pace", "allow_pts", "allow_reb", "allow_ast"],
    "SCRIPT": ["absm", "exp_pts", "exp_pace"],
    "CTX": ["home", "playoff", "pos"],
}
ALL = list(GROUPS)


def load():
    """Feature table (Phase III minutes features at h=1 cutoff) with EB participation features attached."""
    f = FE.build(1).reset_index(drop=True)
    e = eb_cached(f)
    for c in e.columns:
        if c not in f.columns:
            f[c] = e[c].to_numpy()
    f["team_qmin_oth"] = f.team_qmin - f.em1 * f.q_prior
    f["date"] = pd.to_datetime(f.tip, utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    # EB rate of the player's own status class (as in PL.xgb_frame)
    ebc = e[[f"eb_c{c}" for c in range(6)]].to_numpy()
    f["eb_c"] = ebc[np.arange(len(f)), f.status.to_numpy(int)]
    return f


def cols_of(groups):
    out = []
    for g in groups:
        out += GROUPS[g]
    return out


SETS = {}
SETS["full"] = ALL
_rm = lambda *g: [x for x in ALL if x not in g]
SETS["drop_STATUS"] = _rm("STATUS", "EBC")             # own report removed (incl. everything indexed by own status); teammates' reports remain in VAC
SETS["drop_EB"] = _rm("EB", "EBC")                      # hierarchical (empirical Bayes) rates removed
for g in ["VAC", "REST", "WORK", "ROLE", "START", "OPP", "SCRIPT"]:
    SETS[f"drop_{g}"] = _rm(g)
SETS["drop_STATUS+EB"] = _rm("STATUS", "EBC", "EB")
SETS["noreport"] = _rm("STATUS", "EBC", "VAC")         # no current-game report-derived information at all
SETS["base"] = ["ROLE", "START", "CTX"]                # own history only
SETS["add_STATUS"] = ["ROLE", "START", "CTX", "STATUS", "EBC"]
for g in ["VAC", "REST", "WORK", "OPP", "SCRIPT"]:
    SETS[f"add_{g}"] = ["ROLE", "START", "CTX", g]
SETS["add_STATUS+EB"] = ["ROLE", "START", "CTX", "STATUS", "EBC", "EB"]
SETS["add_STATUS+VAC"] = ["ROLE", "START", "CTX", "STATUS", "EBC", "VAC"]
SETS["add_STATUS+VAC+EB"] = ["ROLE", "START", "CTX", "STATUS", "EBC", "VAC", "EB"]

CFG_CLF = {"C": dict(n_estimators=700, max_depth=7, learning_rate=0.03), "D": dict(n_estimators=900, max_depth=7, learning_rate=0.02)}
CFG_REG = {"C": dict(n_estimators=700, max_depth=7, learning_rate=0.025), "D": dict(n_estimators=900, max_depth=7, learning_rate=0.018)}


def clf(cfg):
    return XGBClassifier(min_child_weight=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=2, random_state=SEED,
                         tree_method="hist", **CFG_CLF[cfg])


def reg(cfg):
    return XGBRegressor(min_child_weight=30, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=2, random_state=SEED,
                        tree_method="hist", objective="reg:squarederror", **CFG_REG[cfg])


def ll_each(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(diff, clusters, n_boot=2000):
    r = paired_bootstrap(diff, clusters, n_boot=n_boot)
    return {"mean": r["mean"], "lo": r["ci95"][0], "hi": r["ci95"][1], "p": r["p"], "n": r["n"], "clusters": r["n_clusters"]}
