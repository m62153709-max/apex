"""nflverse-data releases (GitHub, repository labelled CC-BY-4.0) as the ESPN-free NFL source:
schedules/results (games.csv), injury reports (weekly, Friday official report + practice status), depth charts, rosters.

Status: OK for private research with attribution "nflverse (CC BY 4.0)". Licence text itself not displayed by the repo page (label only);
upstream NFL terms behind the scraped data are not stated: treat publishing raw/player-level tables as NOT cleared; aggregates OK.
Timestamps: injuries have no publish time (week-level); depth charts carry `dt` (update time); use retrieved_at (dated file name) as the
archive clock, the larger of dt/retrieved_at as the information time. games.csv contains betting columns: never used as target.
Every fetch is a new dated file under data/raw/nfl/p4/nflverse/ via apex.data.fetch (single request per file, GitHub release download).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from apex import RAW
from apex.data import fetch

NV = "https://github.com/nflverse/nflverse-data/releases/download"
LICENSE = "CC-BY-4.0 (nflverse-data); upstream NFL terms unverified; attribute nflverse"
FILES = {"games": ("schedules", "games.csv"), "injuries": ("injuries", "injuries_{y}.parquet"),
         "depth": ("depth_charts", "depth_charts_{y}.parquet"), "rosters": ("rosters", "roster_{y}.parquet")}
ALIAS = {"WSH": "WAS", "JAC": "JAX", "LAR": "LA", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")


def collect(kind: str, season: int = 2026, st: str = None) -> Path:
    tag, fn = FILES[kind]
    fn = fn.format(y=season)
    ext = fn.rsplit(".", 1)[1]
    return fetch(f"{NV}/{tag}/{fn}", f"p4/nflverse/{kind}_{season}__{st or stamp()}.{ext}", "nfl", "nflverse-data", LICENSE, pause=1.0)


def team(a: str) -> str:
    return ALIAS.get(a, a)


def games(path) -> pd.DataFrame:
    g = pd.read_csv(path)
    g["home"], g["away"] = g.home_team.map(team), g.away_team.map(team)
    g["completed"] = g.home_score.notna() & g.away_score.notna()
    return g[["game_id", "season", "week", "gameday", "gametime", "home", "away", "home_score", "away_score", "completed", "roof", "stadium"]]


def injuries(path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["team"] = d.team.map(team)
    d["name"] = d.full_name.str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()
    return d[["season", "week", "team", "gsis_id", "name", "position", "report_status", "practice_status"]]


def espn_scoreboard_cached(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(raw_dir.glob("scoreboard*_nfl_*.json")):
        for e in json.loads(f.read_text()).get("events", []):
            c = e["competitions"][0]
            t = {x["homeAway"]: x for x in c["competitors"]}
            rows.append({"day": e["date"][:10], "home": team(t["home"]["team"]["abbreviation"]), "away": team(t["away"]["team"]["abbreviation"]),
                         "completed": bool(e["status"]["type"]["completed"]), "home_score": t["home"].get("score"), "away_score": t["away"].get("score")})
    return pd.DataFrame(rows)


def espn_injuries_cached(path) -> pd.DataFrame:
    rows = []
    for t in json.loads(Path(path).read_text())["injuries"]:
        for i in t["injuries"]:
            rows.append({"team_name": t["displayName"], "name": i["athlete"]["displayName"].lower().replace(".", "").replace("'", ""),
                         "espn_status": i["status"], "date": i.get("date")})
    d = pd.DataFrame(rows)
    d["name"] = d.name.str.replace(r"[^a-z ]", "", regex=True).str.strip()
    return d


def schedule_parity(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Join on home+away+calendar day (UTC date of ESPN start vs nflverse gameday +-1 day: late games cross midnight UTC)."""
    n = new.assign(day=pd.to_datetime(new.gameday))
    o = old.assign(day=pd.to_datetime(old.day))
    m = o.merge(n, on=["home", "away"], suffixes=("_espn", "_nv"))
    m = m[(m.day_espn - m.day_nv).abs() <= pd.Timedelta(days=1)].drop_duplicates(["home", "away", "day_espn"])
    comp = m[m.completed_espn & m.completed_nv]
    mism = comp[(comp.home_score_espn.astype(float) != comp.home_score_nv) | (comp.away_score_espn.astype(float) != comp.away_score_nv)]
    return {"espn_games": int(len(old.drop_duplicates(["home", "away", "day"]))), "joined": int(len(m)), "both_completed": int(len(comp)),
            "score_mismatch": int(len(mism)), "espn_only_final": int((m.completed_espn & ~m.completed_nv).sum()),
            "nflverse_only_final": int((~m.completed_espn & m.completed_nv).sum())}


def injury_parity(nv: pd.DataFrame, espn: pd.DataFrame, week: int) -> dict:
    """ESPN's live status vs the official weekly report_status, on players listed by both. ESPN timestamp can be later than the report."""
    w = nv[nv.week == week].drop_duplicates("name")
    m = espn.merge(w, on="name", how="inner")
    flagged_e = set(espn[espn.espn_status.isin(["Out", "Doubtful", "Questionable", "Injured Reserve"])].name)
    flagged_n = set(w[w.report_status.isin(["Out", "Doubtful", "Questionable"])].name)
    return {"nflverse_week": week, "nflverse_rows": int(len(w)), "espn_rows": int(len(espn)), "joined_on_name": int(len(m)),
            "espn_flagged": len(flagged_e), "nflverse_flagged": len(flagged_n), "flagged_both": len(flagged_e & flagged_n),
            "nflverse_flagged_covered_by_espn_listing": len(flagged_n & set(espn.name))}
