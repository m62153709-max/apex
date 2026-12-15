"""ESPN public scoreboard snapshots: recent final scores and upcoming start times.

`python -m labs.basketball.refresh` fetches a new timestamped snapshot set; build.py applies all cached
snapshots (newest wins)."""
import json
from datetime import datetime, timedelta, timezone
import pandas as pd
from apex import RAW
from apex.data import fetch

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/{league}/scoreboard?dates={d}{extra}"
LEAGUE = {"nba": ("nba", ""), "ncaam": ("mens-college-basketball", "&groups=50&limit=500")}
LICENSE = "ESPN public scoreboard JSON; terms of use apply; facts only (schedule, scores); not redistributed"
TODAY = datetime(2026, 12, 13)


def fetch_snapshots():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    for sport, (league, extra) in LEAGUE.items():
        first, last = (-2, 9) if sport == "nba" else (-2, 4)
        for k in range(first, last + 1):
            d = (TODAY + timedelta(days=k)).strftime("%Y%m%d")
            fetch(URL.format(league=league, d=d, extra=extra), f"scoreboard/{d}__{stamp}.json", sport,
                  "ESPN public scoreboard", LICENSE, pause=0.3)


def events(sport) -> pd.DataFrame:
    rows = []
    for f in sorted((RAW / sport / "scoreboard").glob("*.json"), key=lambda p: p.stem.split("__")[1]):
        stamp = f.stem.split("__")[1]
        for e in json.loads(f.read_text()).get("events", []):
            comp = e["competitions"][0]
            side = {c["homeAway"]: c for c in comp["competitors"]}
            st = comp.get("status", e.get("status"))["type"]
            stats = {h: {s["name"]: s.get("displayValue") for s in side[h].get("statistics", [])} for h in side}
            row = {"game_id": int(e["id"]), "tip": pd.Timestamp(e["date"]).tz_convert("UTC"),
                   "season": e.get("season", {}).get("year"), "season_type": e.get("season", {}).get("type"),
                   "state": st["state"], "status": st["name"], "completed": bool(st["completed"]),
                   "neutral": bool(comp.get("neutralSite", False)), "time_valid": bool(comp.get("timeValid", True)),
                   "venue_city": comp.get("venue", {}).get("address", {}).get("city"), "snapshot": stamp}
            for h, p in (("home", "h_"), ("away", "a_")):
                c = side[h]
                row[f"{h}_id"] = int(c["team"]["id"])
                row[f"{h}_name"] = c["team"].get("displayName")
                row[f"{h}_score"] = float(c.get("score") or 0)
                for src, dst in (("fieldGoalsAttempted", "fga"), ("freeThrowsAttempted", "fta"),
                                 ("offensiveRebounds", "orb"), ("turnovers", "tov"),
                                 ("threePointFieldGoalsAttempted", "fg3a"), ("threePointFieldGoalsMade", "fg3m")):
                    v = stats[h].get(src)
                    row[p + dst] = float(v) if v not in (None, "") else None
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("game_id", keep="last").sort_values(["tip", "game_id"]).reset_index(drop=True)


def apply_refresh(g: pd.DataFrame, sport: str, issues: dict) -> pd.DataFrame:
    """Fill results for games the release files do not yet mark complete."""
    ev = events(sport)
    if ev.empty:
        return g
    ev = ev[ev.completed & (ev.home_score > 0) & (ev.away_score > 0)].set_index("game_id")
    idx = g.index[~g.completed & g.game_id.isin(ev.index)]
    stale = g.game_id.isin(ev.index) & g.completed
    e = ev.loc[g.loc[stale, "game_id"]]
    issues[sport]["scoreboard_vs_release_score_mismatch"] = int(
        ((e.home_score.values != g.loc[stale, "home_score"].values) |
         (e.away_score.values != g.loc[stale, "away_score"].values)).sum())
    issues[sport]["scoreboard_games_cross_checked"] = int(stale.sum())
    for i in idx:
        r = ev.loc[g.at[i, "game_id"]]
        g.at[i, "home_score"], g.at[i, "away_score"], g.at[i, "completed"] = r.home_score, r.away_score, True
        for p in ("h_", "a_"):
            for c in ("fga", "fta", "orb", "tov", "fg3a", "fg3m"):
                if r[p + c] is not None and pd.notna(r[p + c]):
                    g.at[i, p + c] = r[p + c]
    g["poss"] = g.poss.fillna((g.h_fga + 0.44 * g.h_fta - g.h_orb + g.h_tov +
                               g.a_fga + 0.44 * g.a_fta - g.a_orb + g.a_tov) / 2)
    lo, hi = (65, 140) if sport == "nba" else (45, 115)
    g.loc[g.poss.notna() & ~g.poss.between(lo, hi), "poss"] = float("nan")
    issues[sport]["results_added_from_scoreboard"] = int(len(idx))
    return g


if __name__ == "__main__":
    fetch_snapshots()
    for s in LEAGUE:
        ev = events(s)
        print(s, len(ev))
        print(ev[(ev.tip > "2026-12-13T12:00Z")].groupby([ev.tip.dt.date, "status"]).size().head(30))
