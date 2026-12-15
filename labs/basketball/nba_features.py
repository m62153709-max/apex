"""One row per NBA game with strictly pre-game features (all oriented home minus away).

Columns starting with `oracle_` use who actually played TONIGHT. That is not knowable before the game:
they are only for an explicitly labelled upper-bound analysis, never for a forecast.
`inj_` columns use the official NBA injury report timestamped at least one hour before tip-off."""
import re
import unicodedata
from collections import defaultdict, deque
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from apex import PROCESSED
from apex.data import fetch
from labs.basketball.arenas import ALTITUDE, NEUTRAL_CITIES, home_location

OUT = PROCESSED / "basketball"
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
INJ_YEARS = range(2019, 2028)
P_OUT = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.4, "Probable": 0.1, "Available": 0.0}
REPLACEMENT = 0.20  # game score per minute of a replacement player (assumption)


def haversine(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(3958.8 * 2 * np.arcsin(np.sqrt(h)))


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv", "v"))


def game_score(p: pd.DataFrame) -> pd.Series:
    return (p.points + 0.4 * p.field_goals_made - 0.7 * p.field_goals_attempted
            - 0.4 * (p.free_throws_attempted - p.free_throws_made) + 0.7 * p.offensive_rebounds
            + 0.3 * p.defensive_rebounds + p.steals + 0.7 * p.assists + 0.7 * p.blocks - 0.4 * p.fouls - p.turnovers)


def injury_reports(games: pd.DataFrame) -> dict:
    """{(game_id, team_id): {normalised name: p_out}} from the latest report >= 60 min before tip."""
    frames = []
    for y in INJ_YEARS:
        path = fetch(f"{SDV}/nba_stats_injury_report/injury_report_{y}.parquet",
                     f"nba_stats_injury_report/injury_report_{y}.parquet", "nba",
                     "sportsdataverse-data (official NBA injury reports)",
                     "CC-BY-4.0 (sportsdataverse-data); upstream NBA official injury report", pause=0.05)
        frames.append(pd.read_parquet(path, columns=["report_datetime", "game_date", "team", "report_player_name",
                                                     "current_status"]))
    r = pd.concat(frames, ignore_index=True)
    r["report_utc"] = pd.to_datetime(r.report_datetime).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    r = r[r.report_utc.notna() & r.team.notna()].copy()
    r["date_et"] = pd.to_datetime(r.game_date).dt.strftime("%Y-%m-%d")
    r["team_key"] = r.team.map(norm_name).replace({"los angeles clippers": "la clippers"})
    names = {}
    ids = pd.concat([games[["home_id", "home_display_name"]].set_axis(["id", "n"], axis=1),
                     games[["away_id", "away_display_name"]].set_axis(["id", "n"], axis=1)]).dropna().drop_duplicates()
    for i, n in ids.itertuples(index=False):
        names[norm_name(n)] = int(i)
    r["team_id"] = r.team_key.map(names)
    r = r[r.team_id.notna()]
    sides = pd.concat([games[["game_id", "date_et", "tip", "home_id"]].rename(columns={"home_id": "team_id"}),
                       games[["game_id", "date_et", "tip", "away_id"]].rename(columns={"away_id": "team_id"})])
    m = r.merge(sides, on=["date_et", "team_id"])
    m = m[m.report_utc <= m.tip - pd.Timedelta(minutes=60)]
    latest = m.groupby(["game_id", "team_id"]).report_utc.transform("max")
    m = m[m.report_utc == latest]
    out = {}
    for (gid, tid), d in m.groupby(["game_id", "team_id"]):
        listed = {}
        for name, st in zip(d.report_player_name, d.current_status):
            if isinstance(name, str) and st in P_OUT:
                last, _, first = name.partition(",")
                listed[norm_name(f"{first} {last}")] = P_OUT[st]
        out[(int(gid), int(tid))] = listed
    return out


def schedule_features(g: pd.DataFrame) -> pd.DataFrame:
    """Rest, travel, time zones, records and form. Schedule facts update even for unplayed games."""
    hist = defaultdict(lambda: {"season": None})
    rows = []
    cache = {}

    def offset(tz, when):
        z = cache.setdefault(tz, ZoneInfo(tz))
        return when.astimezone(z).utcoffset().total_seconds() / 3600

    prev_wp = {}
    for r in g.itertuples():
        bubble = r.season == 2020 and r.date_et >= "2020-07-01"
        if bubble:
            venue = NEUTRAL_CITIES["Orlando"]
        elif r.neutral and r.venue_address_city in NEUTRAL_CITIES:
            venue = NEUTRAL_CITIES[r.venue_address_city]
        else:
            venue = home_location(r.home_id, r.season)
        day = pd.Timestamp(r.date_et)
        row = {"game_id": r.game_id, "neutral_eff": bool(r.neutral or bubble), "bubble": bubble}
        for side, t in (("h", r.home_id), ("a", r.away_id)):
            s = hist[t]
            if s["season"] != r.season:
                if s["season"] is not None and s["games"]:
                    prev_wp[t] = s["wins"] / s["games"]
                s.update(season=r.season, dates=[], loc=home_location(t, r.season), miles=[], wins=0, games=0,
                         pdiff=0.0, last10=deque(maxlen=10), tp=deque(maxlen=15), opp3=deque(maxlen=15), streak_road=0)
            dates = s["dates"]
            rest = min((day - dates[-1]).days - 1, 4) if dates else 4
            miles = 0.0 if bubble else haversine(s["loc"], venue)
            when = r.tip.to_pydatetime()
            tz = 0.0 if bubble else offset(venue[2], when) - offset(s["loc"][2], when)
            tz = (tz + 12) % 24 - 12
            row.update({
                f"rest_{side}": rest, f"b2b_{side}": int(rest == 0),
                f"g4_{side}": sum((day - x).days <= 3 for x in dates[-4:]),
                f"g7_{side}": sum((day - x).days <= 6 for x in dates[-6:]),
                f"miles_{side}": miles, f"miles7_{side}": miles + sum(m for x, m in s["miles"][-6:] if (day - x).days <= 6),
                f"tz_{side}": tz,
                f"wp_{side}": (s["wins"] + 5 * prev_wp.get(t, 0.5) ) / (s["games"] + 5),
                f"pd_{side}": s["pdiff"] / (s["games"] + 5),
                f"last10_{side}": float(np.sum(s["last10"])) / (len(s["last10"]) + 3),
                f"own3_{side}": (sum(a for a, _ in s["tp"]) + 0.36 * 100) / (sum(b for _, b in s["tp"]) + 100),
                f"opp3_{side}": (sum(a for a, _ in s["opp3"]) + 0.36 * 100) / (sum(b for _, b in s["opp3"]) + 100),
                f"prevwp_{side}": prev_wp.get(t, 0.5),
            })
            s["dates"].append(day)
            s["miles"].append((day, miles))
            s["loc"] = venue
        row["altitude"] = int(r.home_id in ALTITUDE and r.away_id not in ALTITUDE and not row["neutral_eff"])
        rows.append(row)
        if r.completed:
            m = r.home_score - r.away_score
            for side, t, sm, p3, o3 in (("h", r.home_id, m, (r.h_fg3m, r.h_fg3a), (r.a_fg3m, r.a_fg3a)),
                                        ("a", r.away_id, -m, (r.a_fg3m, r.a_fg3a), (r.h_fg3m, r.h_fg3a))):
                s = hist[t]
                s["games"] += 1
                s["wins"] += int(sm > 0)
                s["pdiff"] += sm
                s["last10"].append(sm)
                if np.isfinite(p3[1]):
                    s["tp"].append(p3)
                if np.isfinite(o3[1]):
                    s["opp3"].append(o3)
    return pd.DataFrame(rows)


def availability(g: pd.DataFrame, players: pd.DataFrame, inj: dict):
    """Lagged, injury-report and oracle availability, all as change in available player value
    relative to the average available in the team's previous 10 games."""
    p = players[players.minutes > 0].copy()
    p["gs"] = game_score(p)
    by_game = {k: (d.athlete_id.to_numpy(), d.minutes.to_numpy(float), d.gs.to_numpy(float),
                   d.athlete_display_name.to_numpy()) for k, d in p.groupby(["game_id", "team_id"])}
    pl = {}  # athlete -> dict(min, gs, w_min, team, name)
    teams = defaultdict(lambda: {"season": None, "games": deque(maxlen=10)})
    rows, snap = [], {}

    def value(a):
        s = pl[a]
        rate = (s["gs"] + REPLACEMENT * 200) / (s["m"] + 200)
        return max(rate - REPLACEMENT, 0.0) * s["min"]

    def roster(t):
        ids = set().union(*teams[t]["games"]) if teams[t]["games"] else set()
        return [a for a in ids if pl[a]["team"] == t]

    for r in g.itertuples():
        row = {"game_id": r.game_id}
        for side, t in (("h", r.home_id), ("a", r.away_id)):
            ts = teams[t]
            if ts["season"] != r.season:
                ts.update(season=r.season, games=deque(maxlen=10))
            ro = roster(t)
            vals = {a: value(a) for a in ro}
            full = sum(vals.values())
            recent = np.mean([sum(vals.get(a, 0.0) for a in gm) for gm in ts["games"]]) if ts["games"] else 0.0
            lag = (sum(vals.get(a, 0.0) for a in ts["games"][-1]) - recent) if ts["games"] else 0.0
            listed = inj.get((r.game_id, t))
            if listed is None or not ts["games"]:
                row[f"inj_delta_{side}"], row[f"inj_has_{side}"], row[f"inj_missing_{side}"] = 0.0, 0, 0.0
            else:
                miss = sum(v * listed.get(pl[a]["name"], 0.0) for a, v in vals.items())
                row[f"inj_delta_{side}"], row[f"inj_has_{side}"], row[f"inj_missing_{side}"] = full - miss - recent, 1, miss
            tonight = by_game.get((r.game_id, t))
            if tonight is not None and ts["games"]:
                row[f"oracle_delta_{side}"] = sum(value(a) for a in tonight[0] if a in pl) - recent
            else:
                row[f"oracle_delta_{side}"] = 0.0
            row[f"lag_delta_{side}"] = float(lag)
        rows.append(row)
        if r.completed:
            for t in (r.home_id, r.away_id):
                tonight = by_game.get((r.game_id, t))
                if tonight is None:
                    continue
                for a, mn, gs, name in zip(*tonight):
                    s = pl.setdefault(a, {"min": mn, "gs": 0.0, "m": 0.0, "team": t, "name": norm_name(name)})
                    s["min"] += 0.15 * (mn - s["min"])
                    s["gs"] = 0.985 * s["gs"] + gs
                    s["m"] = 0.985 * s["m"] + mn
                    s["team"] = t
                teams[t]["games"].append(set(tonight[0].tolist()))
    for a, s in pl.items():
        snap[a] = {"value": value(a), "team": s["team"], "name": s["name"], "min": s["min"]}
    current = {int(t): [int(a) for a in roster(t)] for t in list(teams)}
    return pd.DataFrame(rows), snap, current


def load_games():
    g = pd.read_parquet(OUT / "nba_games.parquet")
    g = g[g.completed | (g.status_type_name == "STATUS_SCHEDULED")]
    return g.sort_values(["tip", "game_id"]).reset_index(drop=True)


def build():
    g = load_games()
    players = pd.read_parquet(OUT / "nba_players.parquet")
    inj = injury_reports(g)
    sf = schedule_features(g)
    av, snap, roster = availability(g, players, inj)
    f = g.merge(sf, on="game_id").merge(av, on="game_id")
    f["neutral"] = f.neutral_eff
    f.to_parquet(OUT / "nba_features_base.parquet", index=False)
    pd.to_pickle({"players": snap, "roster": roster}, OUT / "nba_player_values.pkl")
    return f


if __name__ == "__main__":
    f = build()
    d = f[f.completed]
    print(len(f), len(d))
    print("injury coverage by season", d.groupby("season").inj_has_h.mean().round(3).to_dict())
