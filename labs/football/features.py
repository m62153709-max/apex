"""NFL data loading and strictly pre-game sequential features (nflverse)."""
import numpy as np
import pandas as pd

from apex.data import fetch

BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
LIC = "CC-BY-4.0 (nflverse-data)"
YEARS = range(2006, 2027)
OLD = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# Approximate stadium-city coordinates and UTC offset (standard time). Hand-entered geography, used only for travel.
CITY = {
    "ARI": (33.5, -112.3, -7), "ATL": (33.8, -84.4, -5), "BAL": (39.3, -76.6, -5), "BUF": (42.8, -78.8, -5),
    "CAR": (35.2, -80.9, -5), "CHI": (41.9, -87.6, -6), "CIN": (39.1, -84.5, -5), "CLE": (41.5, -81.7, -5),
    "DAL": (32.7, -97.1, -6), "DEN": (39.7, -105.0, -7), "DET": (42.3, -83.0, -5), "GB": (44.5, -88.1, -6),
    "HOU": (29.7, -95.4, -6), "IND": (39.8, -86.2, -5), "JAX": (30.3, -81.6, -5), "KC": (39.0, -94.5, -6),
    "LA": (34.0, -118.3, -8), "LAC": (34.0, -118.3, -8), "LV": (36.1, -115.2, -8), "MIA": (26.0, -80.2, -5),
    "MIN": (45.0, -93.3, -6), "NE": (42.1, -71.3, -5), "NO": (30.0, -90.1, -6), "NYG": (40.8, -74.1, -5),
    "NYJ": (40.8, -74.1, -5), "PHI": (39.9, -75.2, -5), "PIT": (40.4, -80.0, -5), "SEA": (47.6, -122.3, -8),
    "SF": (37.4, -122.0, -8), "TB": (28.0, -82.5, -5), "TEN": (36.2, -86.8, -6), "WAS": (38.9, -76.9, -5),
}


def city(team, season):
    if team == "LA" and season <= 2015:
        return (38.6, -90.2, -6)      # St. Louis
    if team == "LAC" and season <= 2016:
        return (32.8, -117.1, -8)     # San Diego
    if team == "LV" and season <= 2019:
        return (37.8, -122.2, -8)     # Oakland
    return CITY[team]


def km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(2 * 6371 * np.arcsin(np.sqrt(h)))


def path(tag, name):
    return fetch(f"{BASE}{tag}/{name}", name, "nfl", f"nflverse-data {tag}", LIC)


def load_games():
    g = pd.read_csv(path("schedules", "games.csv"))
    g = g[g.season.isin(YEARS)].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(OLD)
    return g.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)


def load_pbp_agg():
    """Per (game, offence) efficiency and per (game, passer) dropback EPA."""
    team, qb = [], []
    cols = ["game_id", "posteam", "epa", "success", "pass", "rush", "qb_dropback", "passer_id", "qb_epa"]
    for y in YEARS:
        p = pd.read_parquet(path("pbp", f"play_by_play_{y}.parquet"), columns=cols)
        p["posteam"] = p["posteam"].replace(OLD)
        s = p[((p["pass"] == 1) | (p["rush"] == 1)) & p.epa.notna() & p.posteam.notna()]
        team.append(s.groupby(["game_id", "posteam"]).agg(epa=("epa", "mean"), succ=("success", "mean"),
                                                          plays=("epa", "size")).reset_index())
        d = p[(p.qb_dropback == 1) & p.qb_epa.notna() & p.passer_id.notna()]
        qb.append(d.groupby(["game_id", "passer_id"]).agg(qb_epa=("qb_epa", "sum"), db=("qb_epa", "size")).reset_index())
    team = {(r.game_id, r.posteam): (r.epa, r.succ, r.plays) for r in pd.concat(team).itertuples()}
    q = {}
    for r in pd.concat(qb).itertuples():
        q.setdefault(r.game_id, []).append((r.passer_id, r.qb_epa, r.db))
    return team, q


def elo_run(g, k=20.0, hfa=45.0, carry=0.67, mov=True, qb_c=0.0, qb_delta=None):
    """Pre-game Elo difference (home minus away, incl. home field) and final ratings."""
    r, season = {}, None
    diff = np.zeros(len(g))
    for i, x in enumerate(g.itertuples()):
        if x.season != season:
            r = {t: 1500 + carry * (v - 1500) for t, v in r.items()}
            season = x.season
        rh, ra = r.get(x.home_team, 1500.0), r.get(x.away_team, 1500.0)
        d = rh - ra + (0 if x.location == "Neutral" else hfa)
        if qb_c:
            d += qb_c * qb_delta[i]
        diff[i] = d
        if np.isnan(x.result):
            continue
        e = 1 / (1 + 10 ** (-d / 400))
        s = 0.5 if x.result == 0 else float(x.result > 0)
        mult = 1.0
        if mov:
            wd = d if x.result > 0 else -d
            mult = np.log(abs(x.result) + 1) * 2.2 / (max(wd, -400) * 0.001 + 2.2) if x.result != 0 else 1.0
        delta = k * mult * (s - e)
        r[x.home_team], r[x.away_team] = rh + delta, ra - delta
    return diff, r


def team_features(g, agg, hl=8.0, carry=0.6, qb_hl=16.0, qb_k=200.0, qb_prior=-0.08):
    """One row per game with home_*/away_* pre-game state. Unplayed games use the current state."""
    team_stats, qb_stats = agg
    a = 1 - 0.5 ** (1 / hl)
    qdec = 0.5 ** (1 / qb_hl)
    T, Q, season = {}, {}, None
    lg = {"epa": 0.0, "succ": 0.44, "plays": 63.0, "pts": 22.0}
    blank = lambda: {"off": 0.0, "def": 0.0, "soff": 0.0, "sdef": 0.0, "pm": 0.0, "win": 0.5,
                     "pf": 0.0, "pa": 0.0, "plays": 0.0, "qbavg": None, "last_qb": None}
    qval = lambda q: (Q.get(q, (0, 0))[0] + qb_k * qb_prior) / (Q.get(q, (0, 0))[1] + qb_k)
    rows = []
    for x in g.itertuples():
        if x.season != season:
            for t in T.values():
                for key in ("off", "def", "soff", "sdef", "pm", "pf", "pa", "plays"):
                    t[key] *= carry
                t["win"] = 0.5 + carry * (t["win"] - 0.5)
            season = x.season
        row = {"game_id": x.game_id, "lg_pts": lg["pts"]}
        sides = {}
        for side, tm, qid in (("home", x.home_team, x.home_qb_id), ("away", x.away_team, x.away_qb_id)):
            t = T.setdefault(tm, blank())
            if not isinstance(qid, str):
                qid = t["last_qb"]
            v = qval(qid)
            base = t["qbavg"] if t["qbavg"] is not None else v
            sides[side] = (tm, t, qid, v)
            row.update({f"{side}_{key}": t[key] for key in ("off", "def", "soff", "sdef", "pm", "win", "pf", "pa", "plays")})
            row[f"{side}_qb"] = v
            row[f"{side}_qbd"] = v - base
        rows.append(row)
        if np.isnan(x.result):
            continue
        obs = {s: team_stats.get((x.game_id, sides[s][0])) for s in sides}
        pre = {s: dict(sides[s][1]) for s in sides}
        for side, opp, pts, opts in (("home", "away", x.home_score, x.away_score),
                                     ("away", "home", x.away_score, x.home_score)):
            tm, t, qid, v = sides[side]
            o, po = obs[side], obs[opp]
            if o is not None and po is not None:
                # opponent-adjusted: remove the opponent's pre-game defensive/offensive rating
                t["off"] += a * ((o[0] - lg["epa"] - pre[opp]["def"]) - t["off"])
                t["def"] += a * ((po[0] - lg["epa"] - pre[opp]["off"]) - t["def"])
                t["soff"] += a * ((o[1] - lg["succ"] - pre[opp]["sdef"]) - t["soff"])
                t["sdef"] += a * ((po[1] - lg["succ"] - pre[opp]["soff"]) - t["sdef"])
                t["plays"] += a * ((o[2] - lg["plays"]) - t["plays"])
            t["pm"] += a * ((pts - opts) - t["pm"])
            t["win"] += a * ((0.5 if pts == opts else float(pts > opts)) - t["win"])
            t["pf"] += a * ((pts - lg["pts"]) - t["pf"])
            t["pa"] += a * ((opts - lg["pts"]) - t["pa"])
            t["qbavg"] = v if t["qbavg"] is None else 0.8 * t["qbavg"] + 0.2 * v
            t["last_qb"] = qid
        for o in obs.values():
            if o is not None:
                for j, key in enumerate(("epa", "succ", "plays")):
                    lg[key] += 0.004 * (o[j] - lg[key])
        lg["pts"] += 0.008 * ((x.home_score + x.away_score) / 2 - lg["pts"])
        for qid, e, n in qb_stats.get(x.game_id, []):
            s0, n0 = Q.get(qid, (0.0, 0.0))
            Q[qid] = (s0 * qdec + e, n0 * qdec + n)
    return pd.DataFrame(rows), T, {q: qval(q) for q in Q}


GROUPS = {
    "base": ["elo", "home"],
    "record": ["d_win", "d_pm"],
    "epa": ["d_off", "d_def", "d_soff", "d_sdef"],
    "qb": ["d_qb", "d_qbd"],
    "rest": ["rest"],
    "travel": ["travel", "tz"],
    "weather": ["dome", "wind", "cold", "dome_visitor_cold"],
}
DOME_TEAMS = {"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LA", "LV", "MIN", "NO"}


def design(g, tf, elo_diff):
    """Merge schedule, team state and Elo into the model matrix (home minus away)."""
    d = g.merge(tf, on="game_id", how="left", validate="1:1")
    assert len(d) == len(g)
    d["elo"] = elo_diff / 100
    d["home"] = (d.location != "Neutral").astype(float)
    for k in ("win", "pm", "off", "def", "soff", "sdef", "qb", "qbd"):
        d[f"d_{k}"] = d[f"home_{k}"] - d[f"away_{k}"]
    d["rest"] = (d.home_rest - d.away_rest).clip(-7, 7).astype(float)
    travel, tz = [], []
    for x in d.itertuples():
        h, a = city(x.home_team, x.season), city(x.away_team, x.season)
        neutral = x.location == "Neutral"
        travel.append(0.0 if neutral else km(h, a) / 1000)
        tz.append(0.0 if neutral else float(abs(h[2] - a[2])))
    d["travel"], d["tz"] = travel, tz
    roof = d.roof.fillna("closed")  # only retractable-roof venues are blank for future games
    d["dome"] = roof.isin(["dome", "closed"]).astype(float)
    d["wind"] = np.where(d.dome == 1, 0.0, d.wind.fillna(8.0))
    temp = np.where(d.dome == 1, 70.0, d.temp.fillna(60.0))
    d["cold"] = (temp < 40).astype(float)
    d["dome_visitor_cold"] = d.cold * d.away_team.isin(DOME_TEAMS).astype(float)
    # symmetric (both-team) quantities for totals
    for k in ("off", "def", "pf", "pa", "plays", "qb"):
        d[f"s_{k}"] = d[f"home_{k}"] + d[f"away_{k}"]
    return d
