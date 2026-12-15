"""Pre-game team frames on current data, reusing the Phase I feature code and specifications unchanged."""
import pandas as pd

from labs.basketball import common as C
from labs.basketball import nba_features as N
from labs.basketball.exp_ncaam import frame as ncaam_frame
from labs.basketball.tune import load as phase1_load

PH1_NAMES = {"pts": "points", "reb": "rebounds", "ast": "assists", "fg3m": "three_point_field_goals_made"}


def nba_base(g, p, status):
    """Phase I feature base (schedule + availability) for current games; `status` from data.status_at."""
    g = g[g.completed | (g.status_type_name == "STATUS_SCHEDULED")].sort_values(["tip", "game_id"]).reset_index(drop=True)
    inj = {k: {n: N.P_OUT[s] for n, s in listed.items()} for k, (submitted, listed) in status.items() if submitted}
    sf = N.schedule_features(g)
    av, _, _ = N.availability(g, p.rename(columns=PH1_NAMES), inj)
    f = g.merge(sf, on="game_id").merge(av, on="game_id")
    f["neutral"] = f.neutral_eff
    return f


def nba_frame(base):
    C.load = lambda sport: base.copy()
    try:
        g = C.nba_model_frame(None)
    finally:
        C.load = phase1_load
    g["home_win"] = (g.margin > 0).astype(int)
    return g


def ncaam_current(games):
    g = games[games.completed | (games.status_type_name == "STATUS_SCHEDULED")]
    g = g.sort_values(["tip", "game_id"]).reset_index(drop=True)
    C.load = lambda sport: g.copy()
    try:
        return ncaam_frame(None)
    finally:
        C.load = phase1_load
