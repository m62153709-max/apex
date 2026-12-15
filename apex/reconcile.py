"""Attach final scores to elapsed forecasts. `uv run python -m apex.reconcile`. Forecasts are never modified."""
import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import pandas as pd
from . import ledger
from .data import fetch

NFL_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/{}/scoreboard?dates={}{}"
LEAGUE = {"nba": ("nba", ""), "ncaam": ("mens-college-basketball", "&groups=50&limit=500")}

def pending(now):
    done = {o["event_id"] for o in ledger.outcomes()}
    return {f["event_id"]: f for f in ledger.forecasts()
            if f["event_id"] not in done and f.get("kind", "game") == "game"  # player outcomes: lab plugins
            and datetime.fromisoformat(f["event_start"]) < now - timedelta(hours=3)}

def main():
    ledger.verify()
    now = datetime.now(timezone.utc)
    todo, stamp, n = pending(now), now.strftime("%Y%m%dT%H%M%SZ"), 0
    if any(f["sport"] == "nfl" for f in todo.values()):
        g = pd.read_csv(fetch(NFL_URL, f"reconcile/games__{stamp}.csv", "nfl", "nflverse-data schedules",
                              "CC-BY-4.0 (nflverse-data)")).set_index("game_id")
        for eid, f in todo.items():
            if f["sport"] == "nfl" and eid in g.index and pd.notna(g.loc[eid, "home_score"]):
                r = g.loc[eid]
                ledger.record_outcome(eid, {"home_score": int(r.home_score), "away_score": int(r.away_score)}, NFL_URL)
                n += 1
    for sport, (league, extra) in LEAGUE.items():
        mine = {k: f for k, f in todo.items() if f["sport"] == sport}
        days = {datetime.fromisoformat(f["event_start"]).astimezone(ZoneInfo("America/New_York")).strftime("%Y%m%d")
                for f in mine.values()}
        for d in sorted(days):
            url = ESPN.format(league, d, extra)
            path = fetch(url, f"reconcile/{d}__{stamp}.json", sport, "ESPN public scoreboard",
                         "ESPN terms of use; facts only; not redistributed")
            for e in json.loads(path.read_text()).get("events", []):
                eid, comp = f"{sport}-{e['id']}", e["competitions"][0]
                if eid in mine and comp.get("status", e.get("status"))["type"]["completed"]:
                    s = {c["homeAway"]: int(c["score"]) for c in comp["competitors"]}
                    ledger.record_outcome(eid, {"home_score": s["home"], "away_score": s["away"]}, url)
                    n += 1
    print(f"recorded {n} outcomes; {len(pending(now))} elapsed forecasts still without a final score")

if __name__ == "__main__":
    main()
