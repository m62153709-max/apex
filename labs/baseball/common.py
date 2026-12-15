"""Shared loaders: Retrosheet season CSVs, MLB Stats API schedule, park table."""
import json
import zipfile
import numpy as np
import pandas as pd
from apex import RAW, PROCESSED

RAWB = RAW / "mlb"
OUT = PROCESSED / "mlb"
YEARS = range(2015, 2027)
FRANCHISE = {"OAK": "ATH"}  # Athletics relocation
# MLB Stats API team id -> Retrosheet team code
MLBAM_TEAM = {108: "ANA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHN", 113: "CIN", 114: "CLE", 115: "COL",
              116: "DET", 117: "HOU", 118: "KCA", 119: "LAN", 120: "WAS", 121: "NYN", 133: "ATH", 134: "PIT",
              135: "SDN", 136: "SEA", 137: "SFN", 138: "SLN", 139: "TBA", 140: "TEX", 141: "TOR", 142: "MIN",
              143: "PHI", 144: "ATL", 145: "CHA", 146: "MIA", 147: "NYA", 158: "MIL"}
# wind direction relative to the field, degrees clockwise from the home->centre-field line (direction blown TO)
WIND_DEG = {"tocf": 0, "torf": 45, "tolf": -45, "ltor": 90, "rtol": -90, "fromcf": 180, "fromlf": 135,
            "fromrf": -135}


def retro(year, name, usecols=None):
    with zipfile.ZipFile(RAWB / "retrosheet" / f"{year}csvs.zip") as z:
        with z.open(f"{year}{name}.csv") as f:
            return pd.read_csv(f, usecols=usecols, low_memory=False)


def gameinfo():
    cols = ["gid", "visteam", "hometeam", "site", "date", "number", "starttime", "temp", "winddir", "windspeed",
            "sky", "gametype", "vruns", "hruns", "suspend"]
    g = pd.concat([retro(y, "gameinfo", cols).assign(season=y) for y in YEARS], ignore_index=True)
    g = g[g.gametype == "regular"].copy()
    for c in ("visteam", "hometeam"):
        g[c] = g[c].replace(FRANCHISE)
    g["date"] = pd.to_datetime(g.date.astype(str), format="%Y%m%d")
    g["temp"] = pd.to_numeric(g.temp, errors="coerce")
    g.loc[(g.temp < 25) | (g.temp > 125), "temp"] = np.nan  # 0 = unrecorded
    g["windspeed"] = pd.to_numeric(g.windspeed, errors="coerce")
    g.loc[(g.windspeed < 0) | (g.windspeed > 60), "windspeed"] = np.nan
    deg = g.winddir.map(WIND_DEG)
    g["wind_deg"] = deg
    g["wind_out"] = (g.windspeed * np.cos(np.radians(deg))).fillna(0.0)
    g.loc[g.sky == "dome", "wind_out"] = 0.0
    return g.sort_values(["date", "number", "gid"]).reset_index(drop=True)


def schedule():
    rows = []
    for y in YEARS:
        js = json.loads((RAWB / "statsapi" / f"schedule_{y}.json").read_text())
        for d in js["dates"]:
            for gm in d["games"]:
                t = gm["teams"]
                rows.append({"game_pk": gm["gamePk"], "season": y, "official": gm.get("officialDate", d["date"]),
                             "venue_id": str(gm["venue"]["id"]), "venue_name": gm["venue"]["name"],
                             "game_number": gm.get("gameNumber", 1), "double": gm.get("doubleHeader", "N"),
                             "home_id": t["home"]["team"]["id"], "away_id": t["away"]["team"]["id"],
                             "home_score": t["home"].get("score"), "away_score": t["away"].get("score"),
                             "state": gm["status"].get("detailedState"), "game_time": gm["gameDate"]})
    s = pd.DataFrame(rows)
    # postponed games appear twice; keep the played instance
    s = s[s.state.isin(["Final", "Completed Early", "Game Over"]) | s.state.str.startswith("Completed")]
    s = s.drop_duplicates("game_pk", keep="last")
    s["date"] = pd.to_datetime(s.official)
    s["hometeam"] = s.home_id.map(MLBAM_TEAM)
    s["visteam"] = s.away_id.map(MLBAM_TEAM)
    return s.dropna(subset=["hometeam", "visteam"])


def parks():
    p = pd.read_parquet(RAWB / "parks" / "mlb_park_dimensions.parquet")
    p["venue_id"] = p.venue_id.astype(str)
    p["season"] = p.season.astype(int)
    return p
