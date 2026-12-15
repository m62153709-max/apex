"""Box-score features per player and month, knowable before the month starts (decayed sums over earlier months only).
Used (a) as the mean of the BPM-prior RAPM and (b) for experience (years since first box-score season, 2004+) as an age proxy."""
import numpy as np
import pandas as pd

from apex import RAW
from labs.basketball.phase3.lineup.stints import OUT

STATS = ["points", "field_goals_attempted", "free_throws_attempted", "three_point_field_goals_made", "offensive_rebounds",
         "defensive_rebounds", "assists", "steals", "blocks", "turnovers", "fouls"]
HL = 12.0


def month_index(m):
    y, mo = int(m[:4]), int(m[5:7])
    return y * 12 + mo - 1


def build(first_year=2015, last_year=2027, hl=HL):
    parts = []
    for y in range(first_year, last_year + 1):
        b = pd.read_parquet(RAW / "nba" / "espn_nba_player_boxscores" / f"player_box_{y}.parquet",
                            columns=["athlete_id", "game_date", "minutes", "athlete_position_abbreviation"] + STATS)
        parts.append(b)
    b = pd.concat(parts, ignore_index=True)
    b = b[b.minutes.fillna(0) > 0].copy()
    b["month"] = pd.to_datetime(b.game_date).dt.strftime("%Y-%m")
    first = {}
    for y in range(2004, 2028):
        a = pd.read_parquet(RAW / "nba" / "espn_nba_player_boxscores" / f"player_box_{y}.parquet", columns=["athlete_id", "minutes"])
        for aid in a.athlete_id[a.minutes.fillna(0) > 0].unique():
            first.setdefault(int(aid), y)
    ath = np.sort(b.athlete_id.unique())
    pos = {a: i for i, a in enumerate(ath)}
    b["i"] = b.athlete_id.map(pos)
    cols = ["minutes"] + STATS
    mo = sorted(b.month.unique())
    allm = pd.period_range(mo[0], "2027-01", freq="M").strftime("%Y-%m").tolist()
    grp = {m: d for m, d in b.groupby("month")}
    pg = {"PG": "G", "SG": "G", "G": "G", "SF": "F", "PF": "F", "F": "F", "C": "C"}
    S = np.zeros((len(ath), len(cols)))
    lastpos = np.array(["F"] * len(ath), dtype=object)
    d = 0.5 ** (1.0 / hl)
    out = {}
    last_g = np.full(len(ath), -1e9)
    for m in allm:
        # state S holds decayed sums of months strictly before m
        out[m] = {"S": S.copy(), "pos": lastpos.copy(), "lastm": last_g.copy()}
        if m in grp:
            g = grp[m]
            C = np.zeros_like(S)
            np.add.at(C, g.i.to_numpy(), g[cols].fillna(0).to_numpy(float))
            S = d * S + C
            last_g[np.unique(g.i)] = month_index(m)
            pp = g.dropna(subset=["athlete_position_abbreviation"]).drop_duplicates("i", keep="last")
            lastpos[pp.i.to_numpy()] = pp.athlete_position_abbreviation.map(pg).fillna("F").to_numpy()
        else:
            S = d * S
    return ath, first, cols, out


def features(m, ath, first, cols, out, k=400.0):
    """DataFrame indexed by athlete: shrunk per-36 rates, position dummies, experience, minutes (decayed)."""
    st = out[m]
    S = st["S"]
    mins = S[:, 0]
    X = S[:, 1:]
    pos = st["pos"]
    res = pd.DataFrame({"min": mins, "pos": pos}, index=ath)
    mean_rate = {}
    for p in ("G", "F", "C"):
        sel = pos == p
        mean_rate[p] = X[sel].sum(0) / max(mins[sel].sum(), 1.0)
    prior = np.vstack([mean_rate[p] for p in pos])
    rate = (X + k * prior) / (mins[:, None] + k) * 36.0
    for j, c in enumerate(cols[1:]):
        res[c] = rate[:, j]
    season = int(m[:4]) + (1 if int(m[5:7]) >= 8 else 0)
    res["exp"] = [float(np.clip(season - first.get(int(a), season), 0, 18)) for a in ath]
    res["gap"] = np.where(st["lastm"] > 0, month_index(m) - st["lastm"], 99.0)
    return res


if __name__ == "__main__":
    import pickle
    r = build()
    pickle.dump(r, open(OUT / "boxfeat.pkl", "wb"), protocol=4)
    ath, first, cols, out = r
    f = features("2023-12", ath, first, cols, out)
    print(len(ath), f[f["min"] > 500].describe().T.round(2))
