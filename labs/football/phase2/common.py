"""Shared Phase II inputs: games with QB information, snap counts, injury reports. Read-only on data/raw."""
import numpy as np
import pandas as pd

from apex import PROCESSED, RAW
from apex.data import fetch
from labs.football import features as F

INTEL = RAW / "nfl" / "intelligence"
CACHE = PROCESSED / "football"
VAL, TEST = [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025, 2026]
TEAM = {"SD": "LAC", "STL": "LA", "OAK": "LV", "SL": "LA", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
STATUS_W = {"Out": 1.0, "Doubtful": 0.85, "Questionable": 0.25, "Probable": 0.05}
QS = [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]


def nflverse(tag, name):
    """A file the Phase I / intelligence labs already hold, else download it."""
    held = INTEL / name
    if held.exists():
        return held
    return fetch(f"{F.BASE}{tag}/{name}", f"intelligence/{name}", "nfl", f"nflverse-data {tag}", F.LIC)


def players_table():
    return pd.read_parquet(nflverse("players", "players.parquet"),
                           columns=["gsis_id", "display_name", "position", "draft_pick"]).dropna(subset=["gsis_id"])


def snaps(current=None):
    """One row per (game, player) with offence/defence snap shares. `current` overrides the 2026 file."""
    cols = ["game_id", "gsis_id", "team", "position", "offense_snaps", "offense_pct", "defense_pct"]
    out = []
    for y in range(2012, 2027):
        p = current if (y == 2026 and current is not None) else nflverse("snap_counts", f"snap_counts_new_{y}.parquet")
        out.append(pd.read_parquet(p, columns=cols))
    s = pd.concat(out, ignore_index=True).dropna(subset=["gsis_id"])
    s["team"] = s.team.replace(TEAM)
    return s.drop_duplicates(["game_id", "gsis_id"])


def injuries(g, current=None):
    """One row per (game_id, gsis_id): final report status and practice status. Stamped rows at or after kickoff are
    dropped; 2025-26 carry no stamp."""
    out = []
    for y in range(2012, 2027):
        p = current if (y == 2026 and current is not None) else nflverse("injuries", f"injuries_{y}.parquet")
        d = pd.read_parquet(p)
        if "date_modified" not in d:
            d["date_modified"] = pd.NaT
        out.append(d[["season", "week", "team", "gsis_id", "report_status", "practice_status", "date_modified"]])
    inj = pd.concat(out, ignore_index=True)
    inj["team"] = inj.team.replace(TEAM)
    inj["season"], inj["week"] = inj.season.astype(int), inj.week.astype(int)
    long = pd.concat([g[["game_id", "season", "week", "kick", s]].rename(columns={s: "team"})
                      for s in ("home_team", "away_team")])
    inj = inj.merge(long, on=["season", "week", "team"], how="inner")
    ts = pd.to_datetime(inj.date_modified, utc=True, errors="coerce")
    inj = inj[~(ts >= inj.kick)]
    return inj.drop_duplicates(["game_id", "gsis_id"], keep="last")[
        ["game_id", "team", "gsis_id", "report_status", "practice_status"]]


def qb_logs():
    """{game_id: [(passer_id, total qb_epa, dropbacks)]} from play-by-play."""
    return F.load_pbp_agg()[1]


def with_kick(g):
    t = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"))
    g = g.copy()
    g["kick"] = t.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    return g


def load_games():
    return with_kick(F.load_games()).sort_values(["kick", "game_id"]).reset_index(drop=True)


def qrows(levels, mat):
    return [list(np.round(r, 3)) for r in mat]
