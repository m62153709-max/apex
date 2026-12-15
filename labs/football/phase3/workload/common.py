"""Shared loading for the NFL Phase III workload workstream."""
import numpy as np
import pandas as pd

from apex import PROCESSED
from labs.football.phase2 import common as C
from labs.football.phase2.players import population

OUT = PROCESSED / "football_p3" / "workload"
VAL, TEST = C.VAL, C.TEST
Q = np.array(C.QS)
# stat -> (event id, opportunity col in states, share state, team volume key, population, rate num)
SPEC = {
    "targets": ("tgt", "tgt_share", "tgt", "rec", None),
    "rec": ("tgt", "tgt_share", "tgt", "rec", "rec"),
    "rec_yds": ("tgt", "tgt_share", "tgt", "rec", "rec_yds"),
    "carries": ("car", "car_share", "car", "rush", None),
    "rush_yds": ("car", "car_share", "car", "rush", "rush_yds"),
    "pass_att": ("att", "att_share", "att", "pass", None),
    "pass_yds": ("att", "att_share", "att", "pass", "pass_yds"),
}
P2ID = {"pass_yds": "NFL-E12", "rush_yds": "NFL-E13", "rec_yds": "NFL-E14", "rec": "NFL-E15", "targets": "NFL-E16",
        "carries": "NFL-E17", "pass_att": "NFL-E18"}
COUNT = {"targets", "rec", "carries", "pass_att"}


def load_rows():
    R = pd.read_parquet(OUT / "rows.parquet")
    tg = pd.read_parquet(OUT / "team_games.parquet")
    state = [c for c in R.columns if "_h" in c or c.startswith("d_") or c == "n_log"]
    R[state] = R[state].fillna(0.0)
    R = R.merge(tg[["game_id", "team"] + [c for c in tg.columns if c.startswith(("own_", "allow_"))]],
                on=["game_id", "team"], how="left")
    return R.sort_values(["kick", "game_id", "team", "pid"]).reset_index(drop=True), tg


def pop_mask(R, stat):
    return np.asarray(population(R, SPEC[stat][3]))


def scale_of(R, stat):
    d = R[pop_mask(R, stat) & (R.played == 1) & (R.season.between(2013, 2017))]
    return float(d[f"y_{stat}"].std())
