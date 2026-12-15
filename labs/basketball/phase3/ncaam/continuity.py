"""Roster continuity per team-season from ESPN player box scores (CC-BY, same source). For team t in season s, using ONLY
the team's first 3 games of the season (so the value is known before its 4th game):
  f_prev = share of last season's team minutes played by athletes who appear (minutes>0) in those 3 games
  f_cur  = share of those 3 games' minutes played by athletes who were on the same team last season
NaN when the team has no previous-season player rows.  Regular season and postseason both count for the previous season
minutes (postseason rosters = same players)."""
import numpy as np
import pandas as pd
from apex import RAW
from labs.basketball.phase3.ncaam import data as D

R = RAW / "ncaam" / "espn_mens_college_basketball_player_boxscores"


def build(years=range(2011, 2028)):
    frames = []
    for y in years:
        p = pd.read_parquet(R / f"player_box_{y}.parquet", columns=["game_id", "game_date", "season", "athlete_id", "team_id", "minutes"])
        frames.append(p)
    p = pd.concat(frames, ignore_index=True)
    p = p[p.athlete_id.notna() & p.minutes.notna() & (p.minutes > 0)].copy()
    p["athlete_id"], p["team_id"] = p.athlete_id.astype("int64"), p.team_id.astype("int64")
    p["game_id"] = p.game_id.astype("int64")
    p["minutes"] = p.minutes.astype(float)
    p = p.drop_duplicates(["game_id", "athlete_id", "team_id"])
    gdate = p.groupby("game_id").game_date.first()
    tg = p[["season", "team_id", "game_id"]].drop_duplicates()
    tg["date"] = tg.game_id.map(gdate)
    tg = tg.sort_values(["season", "team_id", "date", "game_id"])
    tg["k"] = tg.groupby(["season", "team_id"]).cumcount()
    first3 = tg[tg.k < 3][["season", "team_id", "game_id"]]
    cur = p.merge(first3, on=["season", "team_id", "game_id"]).groupby(["season", "team_id", "athlete_id"]).minutes.sum().reset_index()
    tot = p.groupby(["season", "team_id", "athlete_id"]).minutes.sum().reset_index().rename(columns={"minutes": "tot"})
    prev = tot.assign(season=tot.season + 1).rename(columns={"tot": "prev"})
    m = cur.merge(prev, on=["season", "team_id", "athlete_id"], how="left")
    prev_team = prev.groupby(["season", "team_id"]).prev.sum().rename("prev_tot")
    a = m.assign(ret_prev=m.prev.fillna(0)).groupby(["season", "team_id"]).ret_prev.sum().rename("ret")
    b = m.assign(w=np.where(m.prev.notna(), m.minutes, 0.0)).groupby(["season", "team_id"]).agg(w=("w", "sum"), c=("minutes", "sum"))
    out = pd.concat([prev_team, a, b], axis=1).dropna(subset=["prev_tot"]).reset_index()
    out["f_prev"] = out.ret / out.prev_tot
    out["f_cur"] = out.w / out.c
    out = out[["season", "team_id", "f_prev", "f_cur"]]
    out.to_parquet(D.P3 / "continuity.parquet", index=False)
    return out


if __name__ == "__main__":
    o = build()
    print(o.groupby("season")[["f_prev", "f_cur"]].mean().round(3).T.to_string(), len(o))
