"""Pre-game player-game rows. One chronological pass; a row's features use only games finished before it.

Population (unconditional): for each team-game, every player of that team who appeared in one of the team's
previous 10 games, plus anyone on that team's injury report for the game. Whether he played is the target."""
from collections import deque

import numpy as np
import pandas as pd

from labs.basketball.nba_features import norm_name

ALPHAS = [0.1, 0.2, 0.3, 0.45, 0.65]                 # minutes EW weights
DECAYS = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995]       # per-appearance decay of the rate sums
RSTATS = ["pts", "reb", "ast", "fg3a", "fg3m", "use"]
WINDOW = 10
POS = {"G": 0, "PG": 0, "SG": 0, "F": 1, "SF": 1, "PF": 1, "C": 2}
STATUS_CODE = {None: 0, "Out": 1, "Doubtful": 2, "Questionable": 3, "Probable": 4, "Available": 5}


def build(g, p, status, first_season=2012, keep=None):
    """g: games (completed + scheduled, any order); p: player rows; status: data.status_at output.
    Returns one row per candidate per team-game from `first_season` (only game ids in `keep`, if given)."""
    g = g.sort_values(["tip", "game_id"]).reset_index(drop=True)
    p = p.copy()
    p["use"] = p.field_goals_attempted + 0.44 * p.free_throws_attempted + p.turnovers
    p["pos"] = p.athlete_position_abbreviation.map(POS).fillna(1)
    box = {}
    cols = ["athlete_id", "minutes", "starter", "pos"] + RSTATS
    arr = p[cols].to_numpy(float)
    for key, idx in p.groupby(["game_id", "team_id"], sort=False).indices.items():
        a = arr[idx]
        box[key] = a[a[:, 1] > 0]
    names = dict(zip(p.athlete_id, p.athlete_display_name.map(norm_name)))
    by_name = {}
    D = np.array(DECAYS)[:, None]
    AL = np.array(ALPHAS)
    players, teams = {}, {}
    meta, X = [], []
    lg = {"poss": 98.0, "allow": np.array([1.12, 0.45, 0.26, 0.37, 0.13])}   # opponent per-possession totals
    cols_i = [4 + RSTATS.index(s) for s in ["pts", "reb", "ast", "fg3a", "fg3m"]]
    for r in g[["game_id", "season", "tip", "home_id", "away_id", "completed", "poss", "date_et", "season_type"]].itertuples(index=False):
        gid, season, day = r.game_id, r.season, pd.Timestamp(r.date_et).toordinal()
        emit = season >= first_season and (keep is None or gid in keep)
        sides = []
        for t, opp in ((int(r.home_id), int(r.away_id)), (int(r.away_id), int(r.home_id))):
            T = teams.get(t)
            if T is None:
                T = teams[t] = {"season": None, "games": deque(maxlen=WINDOW), "gp": 0, "last": None,
                                "allow": lg["allow"].copy(), "pace": lg["poss"]}
            if T["season"] != season:
                T.update(season=season, gp=0, last=None)
                T["allow"] = 0.5 * T["allow"] + 0.5 * lg["allow"]
            sides.append((t, opp, T))
        if emit:
            for t, opp, T in sides:
                submitted, listed = status.get((int(gid), t), (False, {}))
                cand = set()
                for gm in T["games"]:
                    cand.update(a for a in gm if players[a]["team"] == t)
                matched = {}
                for a in cand:
                    if names.get(a) in listed:
                        matched[a] = listed[names[a]]
                have = {names.get(a) for a in cand}
                for n, st in listed.items():
                    if n not in have and n in by_name:
                        a = max(by_name[n], key=lambda a: (players[a]["team"] == t, players[a]["day"]))
                        cand.add(a)
                        matched[a] = st
                O = teams[opp]
                rest = day - T["last"] - 1 if T["last"] is not None else 5
                orest = day - O["last"] - 1 if O["last"] is not None else 5
                allow = O["allow"] / lg["allow"]
                games = list(T["games"])[::-1]
                for a in cand:
                    s = players[a]
                    played = [a in gm for gm in games]
                    miss = next((i for i, x in enumerate(played) if x), len(played))
                    meta.append((gid, season, r.tip, t, opp, a, s["pos"], int(t == int(r.home_id))))
                    X.append(np.concatenate([
                        s["em"], [s["last"], np.sqrt(s["var"]), s["st"], s["last_st"], s["n"], s["sn"] if s["season"] == season else 0,
                                  miss, np.mean(played[:3]) if played else 0, np.mean(played) if played else 0,
                                  min(day - s["day"], 400), T["gp"], min(rest, 5), min(orest, 5), int(submitted),
                                  STATUS_CODE[matched.get(a)], int(s["team"] != t), int(r.season_type != 2), O["pace"]],
                        allow, s["S"].ravel()]))
        if not r.completed:
            continue
        poss = r.poss if np.isfinite(r.poss) else lg["poss"]
        tot = {}
        for t, opp, T in sides:
            a = box.get((gid, t))
            tot[t] = None if a is None or not len(a) else a[:, cols_i].sum(0) / poss
        for t, opp, T in sides:
            a = box.get((gid, t))
            if a is None or not len(a):
                continue
            appeared = {}
            for row in a:
                aid, mn, starter = int(row[0]), row[1], row[2]
                s = players.get(aid)
                if s is None:
                    s = players[aid] = {"em": np.full(len(AL), mn), "last": mn, "var": 40.0, "st": starter,
                                        "last_st": starter, "n": 0, "sn": 0, "season": season, "day": day, "team": t,
                                        "pos": row[3], "S": np.zeros((len(DECAYS), 1 + len(RSTATS)))}
                    by_name.setdefault(names.get(aid), []).append(aid)
                if s["season"] != season:
                    s["season"], s["sn"] = season, 0
                s["var"] += 0.15 * ((mn - s["em"][2]) ** 2 - s["var"])
                w = np.maximum(AL, 1.0 / (s["n"] + 1))
                s["em"] = s["em"] + w * (mn - s["em"])
                s["st"] += 0.2 * (starter - s["st"])
                s["last"], s["last_st"], s["day"], s["team"], s["pos"] = mn, starter, day, t, row[3]
                s["n"] += 1
                s["sn"] += 1
                s["S"] = D * s["S"] + np.concatenate([[mn], row[4:]])[None, :]
                appeared[aid] = mn
            T["games"].append(appeared)
            T["gp"] += 1
            T["last"] = day
            if tot[opp] is not None:
                T["allow"] += 0.04 * (tot[opp] - T["allow"])
                lg["allow"] += 0.002 * (tot[opp] - lg["allow"])
            T["pace"] += 0.05 * (poss - T["pace"])
            lg["poss"] += 0.002 * (poss - lg["poss"])
    names_x = ([f"em{i}" for i in range(len(ALPHAS))] +
               ["last_min", "min_sd", "st_ew", "last_st", "n", "season_n", "miss", "share3", "share10", "days_since",
                "team_gp", "rest", "opp_rest", "submitted", "status", "new_team", "playoff", "opp_pace"] +
               [f"allow_{s}" for s in ["pts", "reb", "ast", "fg3a", "fg3m"]] +
               [f"S{d}_{c}" for d in range(len(DECAYS)) for c in ["min"] + RSTATS])
    out = pd.DataFrame(np.asarray(X, dtype=np.float32), columns=names_x)
    m = pd.DataFrame(meta, columns=["game_id", "season", "tip", "team_id", "opp_id", "athlete_id", "pos", "home"])
    out = pd.concat([m, out], axis=1)
    y = p[["game_id", "athlete_id", "minutes", "pts", "reb", "ast", "fg3a", "fg3m"]].rename(columns={"minutes": "min"})
    out = out.merge(y, on=["game_id", "athlete_id"], how="left")
    for c in ["min", "pts", "reb", "ast", "fg3a", "fg3m"]:
        out[c] = out[c].fillna(0.0)
    out["played"] = (out["min"] > 0).astype(int)
    out["name"] = out.athlete_id.map(names)
    return out
