"""Game tables for the shared rating framework: one row per game, columns
t (datetime), season, a, b (integer ids; side a is home/first), y (margin a-b, or 1{a won}), home (1 if side a has home
advantage, else 0), plus ids -> names. Sorted chronologically. Read-only on data/raw and data/processed."""
import io
import zipfile

import numpy as np
import pandas as pd

from apex import PROCESSED, RAW


def _encode(df, ca, cb):
    names = pd.unique(pd.concat([df[ca], df[cb]]))
    m = {n: k for k, n in enumerate(names)}
    return df[ca].map(m).to_numpy(int), df[cb].map(m).to_numpy(int), list(names)


def nba():
    g = pd.read_parquet(PROCESSED / "basketball" / "nba_games.parquet")
    g = g[g.completed.astype(bool) & g.season_type.isin([2, 3, 5]) & g.home_score.notna()].copy()
    g["t"] = pd.to_datetime(g.tip, utc=True)
    g = g.sort_values(["t", "game_id"]).reset_index(drop=True)
    a, b, names = _encode(g, "home_id", "away_id")
    return pd.DataFrame({"event_id": g.game_id.astype(str), "t": g.t, "season": g.season.astype(int), "a": a, "b": b,
                         "y": (g.home_score - g.away_score).astype(float),
                         "home": (~g.neutral.astype(bool)).astype(float)}), names


def nfl():
    g = pd.read_csv(RAW / "nfl" / "games.csv")
    g = g[g.home_score.notna() & (g.season >= 1999)].copy()
    g["t"] = pd.to_datetime(g.gameday, utc=True) + pd.to_timedelta(g.gametime.fillna("13:00").str[:5] + ":00")
    g = g.sort_values(["t", "game_id"]).reset_index(drop=True)
    norm = {"STL": "LA", "SD": "LAC", "OAK": "LV"}
    g["home_team"], g["away_team"] = g.home_team.replace(norm), g.away_team.replace(norm)
    a, b, names = _encode(g, "home_team", "away_team")
    return pd.DataFrame({"event_id": g.game_id.astype(str), "t": g.t, "season": g.season.astype(int), "a": a, "b": b,
                         "y": (g.home_score - g.away_score).astype(float),
                         "home": (g.location != "Neutral").astype(float)}), names


def mlb():
    rows = []
    for y in range(2000, 2015):
        with zipfile.ZipFile(RAW / "mlb" / "retrosheet_gl" / f"gl{y}.zip") as z:
            nm = [n for n in z.namelist() if n.lower().endswith(".txt")][0]
            d = pd.read_csv(io.BytesIO(z.read(nm)), header=None, usecols=[0, 1, 3, 6, 9, 10], dtype=str)
        d.columns = ["date", "num", "away", "home", "vruns", "hruns"]
        rows.append(d)
    old = pd.concat(rows)
    old["date"] = pd.to_datetime(old.date, format="%Y%m%d")
    old["hruns"], old["vruns"] = old.hruns.astype(float), old.vruns.astype(float)
    new = pd.read_parquet(PROCESSED / "mlb" / "game_features.parquet", columns=["date", "number", "home", "away",
                                                                                  "hruns", "vruns"])
    new["date"] = pd.to_datetime(new.date)
    new = new.rename(columns={"number": "num"})
    new["num"] = new.num.astype(str)
    g = pd.concat([old[["date", "num", "home", "away", "hruns", "vruns"]], new], ignore_index=True)
    g = g[g.hruns.notna() & (g.hruns != g.vruns)].copy()
    g["season"] = g.date.dt.year
    g["t"] = g.date + pd.to_timedelta(pd.to_numeric(g.num, errors="coerce").fillna(0), unit="h")
    g["t"] = pd.to_datetime(g.t, utc=True)
    g = g.sort_values(["t", "home", "away"]).reset_index(drop=True)
    a, b, names = _encode(g, "home", "away")
    return pd.DataFrame({"event_id": g.date.dt.strftime("%Y%m%d") + "_" + g.home + "_" + g.away + "_" + g.num,
                         "t": g.t, "season": g.season.astype(int), "a": a, "b": b,
                         "y": (g.hruns - g.vruns).astype(float), "home": 1.0}), names


def tennis(tour="atp"):
    f = pd.read_parquet(PROCESSED / "tennis" / f"{tour}_features.parquet",
                        columns=["event_id", "event_time", "season", "y", "completed"])
    f["t"] = pd.to_datetime(f.event_time, utc=True)
    parts = f.event_id.str.split("-", expand=True)
    f["pa"], f["pb"] = parts[3], parts[4]
    f = f.sort_values(["t", "event_id"]).reset_index(drop=True)
    a, b, names = _encode(f, "pa", "pb")
    return pd.DataFrame({"event_id": f.event_id, "t": f.t, "season": f.season.astype(int), "a": a, "b": b,
                         "y": f.y.astype(float), "home": 0.0}), names


def ncaam():
    g = pd.read_parquet(PROCESSED / "basketball" / "ncaam_games.parquet")
    g = g[g.status_type_completed.astype(bool) & g.home_score.notna() & g.away_score.notna()].copy()
    g["t"] = pd.to_datetime(g.date, utc=True)
    g = g.sort_values(["t", "game_id"]).reset_index(drop=True)
    a, b, names = _encode(g, "home_id", "away_id")
    return pd.DataFrame({"event_id": g.game_id.astype(str), "t": g.t, "season": g.season.astype(int), "a": a, "b": b,
                         "y": (g.home_score - g.away_score).astype(float),
                         "home": (~g.neutral_site.astype(bool)).astype(float), "season_type": g.season_type}), names


SPLITS = {   # first/last season of val and test; estimation (train) = everything before val after warm-up
    "nba": dict(warm_end=2005, val=(2019, 2022), test=(2023, 2027)),
    "nfl": dict(warm_end=2002, val=(2018, 2021), test=(2022, 2026)),
    "mlb": dict(warm_end=2004, val=(2022, 2023), test=(2024, 2026)),
    "atp": dict(warm_end=2004, val=(2021, 2023), test=(2024, 2026)),
    "wta": dict(warm_end=2004, val=(2021, 2023), test=(2024, 2026)),
}
LOADERS = {"nba": nba, "nfl": nfl, "mlb": mlb, "atp": lambda: tennis("atp"), "wta": lambda: tennis("wta")}
KIND = {"nba": "gaussian", "nfl": "gaussian", "mlb": "gaussian", "atp": "logistic", "wta": "logistic"}


def load(sport):
    d, names = LOADERS[sport]()
    sp = SPLITS[sport]
    s = d.season
    d["split"] = np.where(s <= sp["warm_end"], "warm", np.where(s < sp["val"][0], "train",
                          np.where(s <= sp["val"][1], "val", np.where(s <= sp["test"][1], "test", "x"))))
    d = d[d.split != "x"].reset_index(drop=True)
    return d, names
