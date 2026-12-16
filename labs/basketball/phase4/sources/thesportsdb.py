"""NBA daily schedule/final scores from TheSportsDB (free documented API key, official endpoints only).

Status: AMBIGUOUS-leaning-OK for private non-commercial research. Terms (read 2026-12-16, thesportsdb.com/docs_terms_of_use.php):
official API endpoints may be scraped/copied/stored locally; "free API to look up data ... while developing and testing";
no site scraping; no reselling; attribution welcome. Not cleared for building a published/ad-supported product (needs Premium).
Free key limit 30 requests/minute; fetch pause is 3 s. Dates are UTC (dateEvent), not ET.
Provides: schedule, status, final score, quarter line (strResult). Does NOT provide: box scores, minutes, lineups, injuries.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from apex.data import fetch

BASE = "https://www.thesportsdb.com/api/v1/json/123"
LEAGUES = {"nba": 4387}
LICENSE = "TheSportsDB free API (docs_terms_of_use.php): official endpoints, local storage allowed, non-commercial research; attribution welcome"
FINAL = {"FT", "AOT", "Match Finished"}


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")


def fetch_day(date_utc: str, sport="nba", st=None) -> Path:
    """One request per UTC date (new dated file name; raw files are immutable)."""
    lid = LEAGUES[sport]
    return fetch(f"{BASE}/eventsday.php?d={date_utc}&l={lid}", f"p4/tsdb/{sport}_{date_utc}__{st or stamp()}.json",
                 sport, "TheSportsDB eventsday", LICENSE, pause=3.0)


def nick(name: str) -> str:
    """Team key shared across sources: last word of the name (Trail Blazers -> blazers)."""
    n = name.lower().replace(".", "").strip()
    return "blazers" if n.endswith("trail blazers") else n.split()[-1]


def parse_day(path) -> pd.DataFrame:
    ev = json.loads(Path(path).read_text()).get("events") or []
    rows = []
    for e in ev:
        done = e.get("strStatus") in FINAL and e.get("intHomeScore") is not None
        rows.append({"source": "thesportsdb", "event_id": e["idEvent"],
                     "start_utc": pd.Timestamp(e["strTimestamp"], tz="UTC"),
                     "home": nick(e["strHomeTeam"]), "away": nick(e["strAwayTeam"]),
                     "home_name": e["strHomeTeam"], "away_name": e["strAwayTeam"], "completed": bool(done),
                     "home_score": int(e["intHomeScore"]) if done else None,
                     "away_score": int(e["intAwayScore"]) if done else None, "status": e.get("strStatus")})
    d = pd.DataFrame(rows, columns=["source", "event_id", "start_utc", "home", "away", "home_name", "away_name",
                                       "completed", "home_score", "away_score", "status"])
    d["start_utc"] = pd.to_datetime(d.start_utc, utc=True)
    return d


def espn_cached(raw_dir: Path) -> pd.DataFrame:
    """Latest cached ESPN scoreboard snapshot per ET day (already on disk; no network)."""
    latest = {}
    for f in sorted(raw_dir.glob("*__*.json")):
        latest[f.name.split("__")[0]] = f
    rows = []
    for f in latest.values():
        for e in json.loads(f.read_text()).get("events", []):
            c = e["competitions"][0]
            t = {x["homeAway"]: x for x in c["competitors"]}
            done = bool(c.get("status", e["status"])["type"]["completed"])
            rows.append({"source": "espn_cached", "event_id": e["id"], "start_utc": pd.Timestamp(e["date"]),
                         "home": nick(t["home"]["team"]["displayName"]), "away": nick(t["away"]["team"]["displayName"]),
                         "completed": done, "home_score": int(t["home"]["score"]) if done else None,
                         "away_score": int(t["away"]["score"]) if done else None})
    d = pd.DataFrame(rows)
    d["start_utc"] = pd.to_datetime(d.start_utc, utc=True)
    return d.sort_values("start_utc").drop_duplicates(["home", "away", "start_utc"], keep="last") if len(d) else d


def parity(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Join on home+away nickname and UTC date (ids differ). Compare completed flag and scores."""
    key = lambda d: d.assign(day=d.start_utc.dt.strftime("%Y-%m-%d")).set_index(["home", "away", "day"])
    n, o = key(new), key(old)
    n, o = n[~n.index.duplicated()], o[~o.index.duplicated()]
    both = n.index.intersection(o.index)
    n, o = n.loc[both], o.loc[both]
    comp = n.completed & o.completed
    return {"new_games": int(len(key(new))), "old_games": int(len(key(old))), "joined": int(len(both)),
            "only_new": int(len(key(new).index.difference(both))), "only_old": int(len(key(old).index.difference(both))),
            "both_completed": int(comp.sum()),
            "score_mismatch": int(((n.home_score != o.home_score) | (n.away_score != o.away_score))[comp].sum()),
            "completed_flag_mismatch": int((n.completed != o.completed).sum()),
            "start_time_max_abs_diff_min": float((n.start_utc - o.start_utc).abs().dt.total_seconds().max() / 60) if len(both) else None}
