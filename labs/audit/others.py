"""Lighter independent re-implementations of the remaining positive claims. No lab code is imported.

`uv run python -m labs.audit.others [ncaam nbatotal nbaplayer nflgames nflplayers mlbruns mlbpa mlbhr]`
These use the auditor's own simple features; they test whether each claimed effect exists, not the exact number.
"""
import json
import sys
import zipfile
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, nbinom, poisson
from sklearn.linear_model import LogisticRegression, Ridge, PoissonRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor
from labs.audit.stats import logloss, crps, cluster_test, show


def fitpred(X, y, tr, te, kind="logit", alpha=3.0):
    sc = StandardScaler().fit(X[tr])
    A, B = sc.transform(X[tr]), sc.transform(X[te])
    if kind == "logit":
        return LogisticRegression(C=0.3, max_iter=3000).fit(A, y[tr]).predict_proba(B)[:, 1], None
    m = Ridge(alpha=alpha).fit(A, y[tr])
    return m.predict(B), float(np.std(y[tr] - m.predict(A)))


def walk(f, cols, y, seasons, first, kind="logit"):
    X = f[cols].to_numpy(float)
    out, sd = np.full(len(f), np.nan), np.full(len(f), np.nan)
    for s in seasons:
        tr = ((f.season >= first) & (f.season < s)).to_numpy()
        te = (f.season == s).to_numpy()
        if te.any():
            p, q = fitpred(X, y, tr, te, kind)
            out[te] = p
            sd[te] = q if q is not None else np.nan
    return out, sd


def gauss_compare(f, label, base, prim, y, seasons, first):
    pb, sb = walk(f, base, y, seasons, first, "ridge")
    pp, sp = walk(f, prim, y, seasons, first, "ridge")
    t = f.season.isin(seasons).to_numpy()
    d = crps(y[t], pp[t], sp[t]) - crps(y[t], pb[t], sb[t])
    show(label, cluster_test(d, f.day.to_numpy()[t]))
    print("     by season:", pd.Series(d).groupby(f.season.to_numpy()[t]).mean().round(4).to_dict())


def binary_compare(f, label, base, prim, y, seasons, first):
    pb, _ = walk(f, base, y, seasons, first)
    pp, _ = walk(f, prim, y, seasons, first)
    t = f.season.isin(seasons).to_numpy()
    d = logloss(y[t], pp[t]) - logloss(y[t], pb[t])
    show(label, cluster_test(d, f.day.to_numpy()[t]))
    print("     by season:", pd.Series(d).groupby(f.season.to_numpy()[t]).mean().round(4).to_dict())


# ---------------------------------------------------------------- college basketball (BB-E06/E07)
def ncaam():
    g = pd.concat([pd.read_parquet(f"data/raw/ncaam/espn_mens_college_basketball_schedules/mbb_schedule_{y}.parquet",
                                   columns=["game_id", "season", "season_type", "date", "home_id", "away_id", "home_score",
                                            "away_score", "status_type_completed", "neutral_site"])
                   for y in range(2011, 2028)]).drop_duplicates("game_id")
    for c in ("home_id", "away_id", "home_score", "away_score"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g[g.status_type_completed.fillna(False).astype(bool) & (g.home_score > 0) & (g.away_score > 0)
          & (g.home_score != g.away_score)].dropna(subset=["home_id", "away_id"])
    g["tip"] = pd.to_datetime(g.date, utc=True, format="ISO8601")
    g["day"] = g.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    g = g.sort_values(["tip", "game_id"]).reset_index(drop=True)
    elo, cnt, prev_cnt = defaultdict(lambda: 1400.0), defaultdict(int), {}
    hist = defaultdict(lambda: {"md": [], "last": None})
    rows, season = [], None
    for day, b in g.groupby("day", sort=True):
        if b.season.iloc[0] != season:
            season = b.season.iloc[0]
            prev_cnt, cnt = dict(cnt), defaultdict(int)
            for t in list(elo):
                elo[t] = 1500 + 0.7 * (elo[t] - 1500)
            hist.clear()
        d = pd.Timestamp(day)
        for x in b.itertuples():
            neutral = bool(x.neutral_site)
            r = {"game_id": x.game_id, "elo": (elo[x.home_id] - elo[x.away_id] + (0 if neutral else 80)) / 100,
                 "hfa": 0.0 if neutral else 1.0,
                 "eligible": prev_cnt.get(x.home_id, 0) >= 15 and prev_cnt.get(x.away_id, 0) >= 15}
            for s, t in (("h", x.home_id), ("a", x.away_id)):
                h = hist[t]
                r[s + "pd"] = sum(h["md"]) / (len(h["md"]) + 4)
                r[s + "l5"] = sum(h["md"][-5:]) / (len(h["md"][-5:]) + 2)
                r[s + "rest"] = min((d - h["last"]).days, 8) if h["last"] is not None else 8
                r[s + "early"] = 1 / (1 + len(h["md"]))
            rows.append(r)
        for x in b.itertuples():
            neutral = bool(x.neutral_site)
            m = x.home_score - x.away_score
            diff = elo[x.home_id] - elo[x.away_id] + (0 if neutral else 80)
            y = float(m > 0)
            delta = 28 * ((abs(m) + 3) ** 0.8 / max(7.5 + 0.006 * (diff if y else -diff), 1)) * (y - 1 / (1 + 10 ** (-diff / 400)))
            elo[x.home_id] += delta
            elo[x.away_id] -= delta
            for t, mm in ((x.home_id, m), (x.away_id, -m)):
                cnt[t] += 1
                hist[t]["md"].append(float(np.clip(mm, -30, 30)))
                hist[t]["last"] = d
    f = g.merge(pd.DataFrame(rows), on="game_id")
    f = f[f.eligible].reset_index(drop=True)
    for k in ("pd", "l5", "rest", "early"):
        f["d_" + k] = f["h" + k] - f["a" + k]
    f["mn"] = f.hearly + f.aearly
    f["elo_early"] = f.elo * f.mn
    base, full = ["elo", "hfa"], ["elo", "hfa", "d_pd", "d_l5", "d_rest", "d_early", "elo_early"]
    margin = (f.home_score - f.away_score).to_numpy(float)
    binary_compare(f, "BB-E06 NCAAM win: context vs own Elo", base, full, (margin > 0).astype(float), range(2023, 2028), 2013)
    gauss_compare(f, "BB-E07 NCAAM margin CRPS: context vs own Elo", base, full, margin, range(2023, 2028), 2013)


# ---------------------------------------------------------------- NBA totals (BB-E03)
def nbatotal():
    from labs.audit.nba import games
    g = games()
    box = pd.concat([pd.read_parquet(f"data/raw/nba/espn_nba_team_boxscores/team_box_{y}.parquet",
                                     columns=["game_id", "team_id", "field_goals_attempted", "free_throws_attempted",
                                              "offensive_rebounds", "turnovers"]) for y in range(2004, 2028)])
    for c in box.columns[2:]:
        box[c] = pd.to_numeric(box[c], errors="coerce")
    box["poss"] = box.field_goals_attempted + 0.44 * box.free_throws_attempted - box.offensive_rebounds + box.turnovers
    poss = box.groupby("game_id").poss.mean().to_dict()
    hist = defaultdict(lambda: {"tot": deque(maxlen=10), "off": None, "dfn": None, "pace": None, "last": None})
    lg = deque(maxlen=300)
    lgp = deque(maxlen=300)
    rows = []
    for day, b in g.groupby("day", sort=True):
        d = pd.Timestamp(day)
        for x in b.itertuples():
            l = np.mean(lg) if lg else 200.0
            lp = np.mean(lgp) if lgp else 92.0
            r = {"game_id": x.game_id, "lg": l, "playoff": float(x.season_type != 2)}
            for s, t in (("h", x.home_id), ("a", x.away_id)):
                h = hist[t]
                r[s + "roll"] = np.mean(h["tot"]) if h["tot"] else l
                r[s + "off"] = h["off"] if h["off"] is not None else l / 2
                r[s + "dfn"] = h["dfn"] if h["dfn"] is not None else l / 2
                r[s + "pace"] = h["pace"] if h["pace"] is not None else lp
                r[s + "b2b"] = float(h["last"] is not None and (d - h["last"]).days == 1)
            rows.append(r)
        for x in b.itertuples():
            tot = x.home_score + x.away_score
            lg.append(tot)
            p = poss.get(x.game_id, np.nan)
            if np.isfinite(p) and p > 60:
                lgp.append(p)
            for t, own, opp in ((x.home_id, x.home_score, x.away_score), (x.away_id, x.away_score, x.home_score)):
                h = hist[t]
                h["tot"].append(tot)
                h["last"] = d
                for k, v in (("off", own), ("dfn", opp), ("pace", p)):
                    if np.isfinite(v):
                        h[k] = v if h[k] is None else h[k] + 0.1 * (v - h[k])
    f = g.merge(pd.DataFrame(rows), on="game_id")
    f["roll"] = (f.hroll + f.aroll) / 2
    total = (f.home_score + f.away_score).to_numpy(float)
    full = ["lg", "roll", "hoff", "aoff", "hdfn", "adfn", "hpace", "apace", "hb2b", "ab2b", "playoff"]
    gauss_compare(f, "BB-E03 NBA total CRPS: ratings vs team rolling-10", ["roll"], full, total, range(2023, 2028), 2006)


# ---------------------------------------------------------------- NBA player points / minutes (BB-E04/E05)
def nbaplayer():
    cols = ["game_id", "season", "athlete_id", "team_id", "game_date_time", "minutes", "points", "starter"]
    p = pd.concat([pd.read_parquet(f"data/raw/nba/espn_nba_player_boxscores/player_box_{y}.parquet", columns=cols)
                   for y in range(2004, 2028)])
    from labs.audit.nba import games
    p["game_id"] = p.game_id.astype("int64")
    p["minutes"] = pd.to_numeric(p.minutes, errors="coerce").fillna(0)
    p["points"] = pd.to_numeric(p.points, errors="coerce").fillna(0)
    p = p[p.game_id.isin(set(games().game_id)) & (p.minutes > 0) & p.athlete_id.notna()]
    p["tip"] = pd.to_datetime(p.game_date_time, utc=True)
    p["st"] = p.starter.fillna(False).astype(float)
    p = p.sort_values(["athlete_id", "tip"]).reset_index(drop=True)
    a = p.groupby("athlete_id", sort=False)
    p["n"] = a.cumcount()
    for c in ("points", "minutes", "st"):
        prior = a[c].shift(1).groupby(p.athlete_id, sort=False)
        p[c + "_r10"] = prior.transform(lambda s: s.rolling(10, min_periods=1).mean())
        p[c + "_r3"] = prior.transform(lambda s: s.rolling(3, min_periods=1).mean())
        p[c + "_ew"] = prior.transform(lambda s: s.ewm(alpha=0.12).mean())
    s = p.groupby(["athlete_id", "season"], sort=False)
    k = s.cumcount()
    for c in ("points", "minutes"):
        last = s[c].mean().rename("prev").reset_index()
        last["season"] += 1
        prev = p[["athlete_id", "season"]].merge(last, how="left", on=["athlete_id", "season"]).prev.to_numpy()
        prev = np.where(np.isnan(prev), p[c + "_r10"].fillna(8 if c == "points" else 18), prev)
        p["savg_" + c] = (s[c].cumsum() - p[c] + 3 * prev) / (k + 3)
    p["last_st"] = a.st.shift(1)
    p["gap"] = (p.tip - a.tip.shift(1)).dt.total_seconds() / 86400
    p = p[p.n >= 5].reset_index(drop=True)
    p["day"] = p.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    feats = [c for c in p.columns if c.endswith(("_r10", "_r3", "_ew")) or c.startswith("savg")] + ["last_st", "gap", "n"]
    X = p[feats].fillna(0).to_numpy(float)
    for target, base, label in (("points", "savg_points", "BB-E04 points CRPS vs season average"),
                                ("minutes", "minutes_r10", "BB-E05 minutes CRPS vs rolling-10")):
        y = p[target].to_numpy(float)
        ds, seas, days = [], [], []
        for s_ in range(2023, 2028):
            tr = ((p.season >= 2006) & (p.season < s_)).to_numpy()
            te = (p.season == s_).to_numpy()
            m = XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, min_child_weight=50, n_jobs=2,
                             random_state=1).fit(X[tr], y[tr])
            out = []
            for mtr, mte in ((p[base].to_numpy(float)[tr], p[base].to_numpy(float)[te]), (m.predict(X[tr]), m.predict(X[te]))):
                Z = np.column_stack([np.ones(len(mtr)), np.sqrt(np.clip(mtr, .5, None))])
                c = np.linalg.lstsq(Z, np.abs(y[tr] - mtr) * np.sqrt(np.pi / 2), rcond=None)[0]
                out.append(crps(y[te], mte, np.clip(c[0] + c[1] * np.sqrt(np.clip(mte, .5, None)), 1, None)))
            ds.append(out[1] - out[0])
            seas += [s_] * int(te.sum())
            days += list(p.day[te])
        d = np.concatenate(ds)
        show(label, cluster_test(d, days))
        print("     by season:", pd.Series(d).groupby(np.array(seas)).mean().round(4).to_dict())


# ---------------------------------------------------------------- NFL ratings / margin / total / key numbers
def nflgames():
    from labs.audit.nfl import games, base_features
    f = base_features(games())
    f = f[f.result.notna()].reset_index(drop=True)
    f["day"] = f.gameday
    m = f.result.to_numpy(float)
    ok = m != 0
    y = (m > 0).astype(float)
    g = f[ok].reset_index(drop=True)
    yb = y[ok]
    test = range(2022, 2027)
    rate = {s: yb[((g.season >= 2006) & (g.season < s) & (g.location != "Neutral")).to_numpy()].mean() for s in test}
    pe, _ = walk(g, ["elo", "home"], yb, test, 2007)
    t = g.season.isin(test).to_numpy()
    d = logloss(yb[t], pe[t]) - logloss(yb[t], g.season[t].map(rate).to_numpy(float))
    show("NFL-E01 Elo vs home rate", cluster_test(d, g.day[t]))
    print("     by season:", pd.Series(d).groupby(g.season.to_numpy()[t]).mean().round(4).to_dict())
    binary_compare(g, "NFL-E02 Elo+record+QB+rest vs Elo", ["elo", "home"], ["elo", "home", "d_pd", "d_qv", "d_qd", "rest"],
                   yb, test, 2007)
    full = ["elo", "home", "d_pd", "d_qv", "d_qd", "rest"]
    gauss_compare(f, "NFL-E05 margin CRPS vs constant", ["home"], full, m, test, 2007)
    gauss_compare(f, "NFL-E05 margin CRPS vs Elo-linear (stronger baseline)", ["elo", "home"], full, m, test, 2007)
    # totals
    pts = defaultdict(lambda: deque(maxlen=10))
    lg = deque(maxlen=256)
    rows = []
    for x in f.itertuples():
        l = np.mean(lg) if lg else 43.0
        r = {"lg": l, "indoor": float(str(x.roof) in ("dome", "closed")),
             "wind_t": 0.0 if str(x.roof) in ("dome", "closed") or pd.isna(x.wind) else float(x.wind)}
        for s, t_ in (("h", x.home_team), ("a", x.away_team)):
            r[s + "t"] = np.mean(pts[t_]) if pts[t_] else l
        rows.append(r)
        lg.append(x.total)
        pts[x.home_team].append(x.total)
        pts[x.away_team].append(x.total)
    tf = pd.concat([f, pd.DataFrame(rows)], axis=1)
    gauss_compare(tf, "NFL-E06 total CRPS vs league average", ["lg"], ["lg", "ht", "at", "hqv", "aqv", "indoor", "wind_t"],
                  tf.total.to_numpy(float), test, 2007)
    # key numbers: own Elo-linear mean, weights from strictly earlier seasons
    mu, sd = walk(f, ["elo", "home"], m, range(2010, 2027), 2006, "ridge")
    x = np.arange(-80, 81)

    def pmf(mu_, sd_, w):
        z = (norm.cdf(x + .5, mu_[:, None], sd_[:, None]) - norm.cdf(x - .5, mu_[:, None], sd_[:, None])) * w[np.abs(x)]
        return z / z.sum(1, keepdims=True)

    out, days, seas = [], [], []
    for s in test:
        tr = (f.season < s).to_numpy() & np.isfinite(mu)
        te = (f.season == s).to_numpy()
        e = pmf(mu[tr], sd[tr], np.ones(81))
        obs = np.bincount(np.abs(m[tr]).astype(int), minlength=81)[:81]
        exp = np.array([e[:, np.abs(x) == k].sum() for k in range(81)])
        w = (obs + 10) / (exp + 10)
        w[25:] = 1
        a, b = pmf(mu[te], sd[te], np.ones(81)), pmf(mu[te], sd[te], w)
        for k in (3, 6, 7, 10):
            yy = (np.abs(m[te]) == k).astype(float)
            out.append(logloss(yy, b[:, np.abs(x) == k].sum(1)) - logloss(yy, a[:, np.abs(x) == k].sum(1)))
            days += list(f.day[te])
            seas += [s] * int(te.sum())
    d = np.concatenate(out)
    show("NFL-E07 key-number reweighting vs Gaussian", cluster_test(d, days))
    print("     by season:", pd.Series(d).groupby(np.array(seas)).mean().round(4).to_dict())


# ---------------------------------------------------------------- NFL player yardage (NFL-E08/E09)
def nflplayers():
    cols = ["player_id", "position", "season", "week", "game_id", "team", "opponent_team", "attempts",
            "passing_yards", "targets", "receiving_yards"]
    s = pd.concat([pd.read_parquet(f"data/raw/nfl/stats_player_week_{y}.parquet", columns=cols) for y in range(2006, 2027)])
    gm = pd.read_csv("data/raw/nfl/games.csv")
    s = s.merge(gm[["game_id", "gameday", "home_team", "spread_line", "home_qb_id", "away_qb_id"]], on="game_id")
    s = s.sort_values(["player_id", "gameday"]).reset_index(drop=True)
    allowed = s.groupby(["game_id", "opponent_team", "gameday"]).passing_yards.sum().reset_index().sort_values("gameday")
    allowed["opp_allow"] = allowed.groupby("opponent_team").passing_yards.transform(lambda v: v.shift(1).rolling(8, min_periods=1).mean())
    s = s.merge(allowed[["game_id", "opponent_team", "opp_allow"]], on=["game_id", "opponent_team"], how="left")
    s = s.sort_values(["player_id", "gameday"]).reset_index(drop=True)
    for label, mask, target, vol in (("NFL-E08 QB passing yards: ridge vs roll8", (s.player_id == s.home_qb_id) | (s.player_id == s.away_qb_id), "passing_yards", "attempts"),
                                     ("NFL-E09 receiving yards: ridge vs roll8", s.position.isin(["WR", "TE", "RB"]), "receiving_yards", "targets")):
        d = s[mask].copy().reset_index(drop=True)
        a = d.groupby("player_id", sort=False)
        for c in (target, vol):
            prior = a[c].shift(1).groupby(d.player_id, sort=False)
            d[c + "_r8"] = prior.transform(lambda v: v.rolling(8, min_periods=1).mean())
            d[c + "_ew"] = prior.transform(lambda v: v.ewm(alpha=0.15).mean())
        d["n"] = a.cumcount()
        if target == "receiving_yards":
            d = d[(d.n >= 4) & (a[vol].shift(1).groupby(d.player_id).transform(lambda v: v.rolling(4).mean()) >= 4)]
        d = d[d.n >= 1].reset_index(drop=True)
        d["day"] = d.gameday
        d["home"] = (d.team == d.home_team).astype(float)
        feats = [target + "_r8", target + "_ew", vol + "_r8", vol + "_ew", "opp_allow", "home", "n"]
        d[feats] = d[feats].fillna(d[feats].median())
        y = d[target].to_numpy(float)
        ds, days, seas = [], [], []
        for s_ in range(2022, 2027):
            tr = (d.season < s_).to_numpy()
            te = (d.season == s_).to_numpy()
            mu, _ = fitpred(d[feats].to_numpy(float), y, tr, te, "ridge", 30.0)
            mtr, _ = fitpred(d[feats].to_numpy(float), y, tr, tr, "ridge", 30.0)
            out = []
            for p_tr, p_te in ((d[target + "_r8"].to_numpy(float)[tr], d[target + "_r8"].to_numpy(float)[te]), (mtr, mu)):
                b1, b0 = np.polyfit(p_tr, np.abs(y[tr] - p_tr), 1)
                out.append(crps(y[te], p_te, np.clip((b0 + b1 * p_te) * np.sqrt(np.pi / 2), 8, None)))
            ds.append(out[1] - out[0])
            days += list(d.day[te])
            seas += [s_] * int(te.sum())
        dd = np.concatenate(ds)
        show(label, cluster_test(dd, days))
        print("     by season:", pd.Series(dd).groupby(np.array(seas)).mean().round(4).to_dict())


# ---------------------------------------------------------------- MLB run distributions (MLB-E02/E03)
def retro(y, name, cols):
    with zipfile.ZipFile(f"data/raw/mlb/retrosheet/{y}csvs.zip") as z, z.open(f"{y}{name}.csv") as fh:
        return pd.read_csv(fh, usecols=cols, low_memory=False)


def mlbruns():
    g = pd.concat([retro(y, "gameinfo", ["gid", "visteam", "hometeam", "site", "date", "number", "vruns", "hruns",
                                        "gametype"]).assign(season=y) for y in range(2015, 2027)])
    g = g[(g.gametype == "regular") & (g.vruns != g.hruns)].sort_values(["date", "number", "gid"]).reset_index(drop=True)
    off, dfn = defaultdict(lambda: deque(maxlen=100)), defaultdict(lambda: deque(maxlen=100))
    site = defaultdict(lambda: deque(maxlen=240))
    lg = deque(maxlen=4000)
    rows = []
    for date, b in g.groupby("date", sort=True):
        l = np.mean(lg) if lg else 4.4
        for x in b.itertuples():
            sf = np.log((sum(site[x.site]) + 40 * 2 * l) / (len(site[x.site]) + 40) / (2 * l))
            for side, t, o, home, runs in (("h", x.hometeam, x.visteam, 1.0, x.hruns), ("a", x.visteam, x.hometeam, 0.0, x.vruns)):
                rows.append({"gid": x.gid, "side": side, "season": x.season, "day": str(date), "y": runs, "lg": np.log(l),
                             "off": np.log((sum(off[t]) + 20 * l) / (len(off[t]) + 20) / l),
                             "dfn": np.log((sum(dfn[o]) + 20 * l) / (len(dfn[o]) + 20) / l), "park": sf, "home": home})
        for x in b.itertuples():
            for t, rs, ra in ((x.hometeam, x.hruns, x.vruns), (x.visteam, x.vruns, x.hruns)):
                off[t].append(rs)
                dfn[t].append(ra)
                lg.append(rs)
            site[x.site].append(x.hruns + x.vruns)
    d = pd.DataFrame(rows)
    X = d[["off", "dfn", "park", "home"]].to_numpy(float)
    X = np.column_stack([X, d.lg])
    tr = d.season.between(2016, 2021).to_numpy()
    mu = PoissonRegressor(alpha=1e-6, max_iter=1000).fit(X[tr], d.y[tr]).predict(X)
    y = d.y.to_numpy(int)
    rs = np.linspace(1.5, 12, 211)
    r = rs[np.argmax([nbinom.logpmf(y[tr], r_, r_ / (r_ + mu[tr])).sum() for r_ in rs])]
    k = np.arange(41)
    pms = {"poisson": poisson.pmf(k[None, :], mu[:, None]), "negbin": nbinom.pmf(k[None, :], r, (r / (r + mu))[:, None])}
    pms = {n: p / p.sum(1, keepdims=True) for n, p in pms.items()}
    te = (d.season >= 2024).to_numpy()
    cr = {n: ((p.cumsum(1) - (k[None, :] >= np.minimum(y, 40)[:, None])) ** 2).sum(1) for n, p in pms.items()}
    print("negbin r", r)
    show("MLB-E02 discrete CRPS negbin - poisson (own mean)", cluster_test((cr["negbin"] - cr["poisson"])[te], d.day[te]))
    print("     by season:", pd.Series((cr["negbin"] - cr["poisson"])[te]).groupby(d.season.to_numpy()[te]).mean().round(4).to_dict())
    h = d.side == "h"
    ih, ia = np.where(h)[0], np.where(~h)[0]
    assert (d.gid.to_numpy()[ih] == d.gid.to_numpy()[ia]).all()
    tot = (y[ih] + y[ia] > 8.5).astype(float)
    p_over = {n: np.clip(1 - sum(p[ih, i] * p[ia].cumsum(1)[:, 8 - i] for i in range(9)), 1e-6, 1 - 1e-6) for n, p in pms.items()}
    te = d.season.to_numpy()[ih] >= 2024
    base = tot[d.season.to_numpy()[ih] <= 2021].mean()
    days = d.day.to_numpy()[ih][te]
    show("MLB-E03 over 8.5: negbin - poisson", cluster_test(logloss(tot[te], p_over["negbin"][te]) - logloss(tot[te], p_over["poisson"][te]), days))
    show("MLB-E03 over 8.5: negbin - constant train rate", cluster_test(logloss(tot[te], p_over["negbin"][te]) - logloss(tot[te], base), days))


# ---------------------------------------------------------------- MLB plate appearances (MLB-E04/E05)
def mlbpa():
    p = pd.concat([retro(y, "plays", ["gid", "batter", "pitcher", "bathand", "pithand", "pa", "k", "walk", "iw", "sh", "xi",
                                      "date", "vis_home", "gametype", "pn"]).assign(season=y) for y in range(2015, 2027)])
    p = p[(p.gametype == "regular") & (p.pa == 1)].sort_values(["date", "gid", "pn"]).reset_index(drop=True)
    p["tto"] = np.minimum(p.groupby(["gid", "pitcher"]).cumcount() // 9, 3)
    first = p.groupby(["gid", "vis_home"]).pitcher.transform("first")
    p["sp"] = (p.pitcher == first).astype(float)
    p = p[(p.iw != 1) & (p.sh != 1) & (p.xi != 1)].reset_index(drop=True)
    p["day"] = (pd.to_datetime(p.date.astype(str)) - pd.Timestamp("2015-01-01")).dt.days
    p["same"] = (p.bathand == p.pithand).astype(float)
    season = p.season.to_numpy()
    lo = lambda q: np.log(np.clip(q, 1e-4, 1 - 1e-4) / (1 - np.clip(q, 1e-4, 1 - 1e-4)))
    for ev, col, label, prior in (("k", "k", "MLB-E04 strikeout", (60, 120)), ("bb", "walk", "MLB-E05 walk", (120, 250))):
        v = p[col].to_numpy(float)
        daily = pd.DataFrame({"day": p.day, "v": v}).groupby("day").v.agg(["sum", "size"]).reindex(range(p.day.max() + 1), fill_value=0)
        roll = daily.rolling(365, min_periods=1).sum().shift(1)
        L = (roll["sum"] / roll["size"]).fillna(v[season == 2015].mean()).to_numpy()[p.day]
        rates = []
        for key, m in (("batter", prior[0]), ("pitcher", prior[1])):
            g = pd.DataFrame({"key": p[key], "day": p.day, "v": v}).groupby(["key", "day"]).v.agg(["sum", "size"]).reset_index()
            out = np.zeros((len(g), 2))
            state, last, ld = np.zeros(2), None, 0
            for i, (k_, day, s_, n_) in enumerate(zip(g.key, g.day, g["sum"], g["size"])):
                state = np.zeros(2) if k_ != last else state * 0.5 ** ((day - ld) / 365)
                last, ld = k_, day
                out[i] = state
                state = state + (s_, n_)
            g["ps"], g["pn_"] = out[:, 0], out[:, 1]
            j = p[[key, "day"]].rename(columns={key: "key"}).merge(g[["key", "day", "ps", "pn_"]], on=["key", "day"], how="left")
            rates.append((j.ps.to_numpy() + m * L) / (j.pn_.to_numpy() + m))
        b, q = rates
        log5 = 1 / (1 + np.exp(-(lo(b) + lo(q) - lo(L))))
        X = np.column_stack([lo(b), lo(q), lo(L), p.same, p.tto, p.sp, p.vis_home])
        tr = (season >= 2016) & (season <= 2021)
        te = season >= 2024
        pred, _ = fitpred(X, v, tr, te, "logit")
        d = logloss(v[te], pred) - logloss(v[te], log5[te])
        show(f"{label}: logistic vs log5", cluster_test(d, p.day[te]))
        print("     by season:", pd.Series(d).groupby(season[te]).mean().round(5).to_dict())


# ---------------------------------------------------------------- MLB home run physics (MLB-E06)
def mlbhr():
    b = []
    for y in range(2016, 2027):
        d = pd.read_parquet(f"data/raw/mlb/statcast/{y}.parquet",
                            columns=["game_pk", "game_type", "type", "events", "launch_speed", "launch_angle", "hc_x", "hc_y",
                                     "home_team", "game_date"],
                            filters=[("type", "==", "X"), ("game_type", "==", "R")])
        b.append(d.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"]).assign(season=y))
    b = pd.concat(b, ignore_index=True)
    b["game_pk"] = b.game_pk.astype("int64")
    env = []
    for y in range(2016, 2027):
        js = json.loads(Path(f"data/raw/mlb/statsapi/schedule_{y}.json").read_text())
        for day in js["dates"]:
            for gm in day["games"]:
                env.append((gm["gamePk"], str(gm["venue"]["id"]), gm["gameDate"], gm["teams"]["home"]["team"]["id"],
                            gm.get("officialDate", day["date"]).replace("-", ""), gm.get("gameNumber", 1),
                            gm.get("doubleHeader", "N")))
    env = pd.DataFrame(env, columns=["game_pk", "venue", "start", "home_id", "date", "gnum", "dh"]).drop_duplicates("game_pk", keep="last")
    codes = {108: "ANA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHN", 113: "CIN", 114: "CLE", 115: "COL", 116: "DET",
             117: "HOU", 118: "KCA", 119: "LAN", 120: "WAS", 121: "NYN", 133: "OAK", 134: "PIT", 135: "SDN", 136: "SEA",
             137: "SFN", 138: "SLN", 139: "TBA", 140: "TEX", 141: "TOR", 142: "MIN", 143: "PHI", 144: "ATL", 145: "CHA",
             146: "MIA", 147: "NYA", 158: "MIL"}
    ri = pd.concat([retro(y, "gameinfo", ["hometeam", "date", "number", "winddir", "windspeed", "sky"]) for y in range(2016, 2027)])
    ri["home"] = ri.hometeam.replace({"ATH": "OAK"})
    ri["key"] = ri.home + ri.date.astype(str) + "_" + ri.number.astype(str)
    env["key"] = env.home_id.map(codes).astype(str) + env.date + "_" + np.where(env.dh != "N", env.gnum, 0).astype(str)
    env = env.merge(ri[["key", "winddir", "windspeed", "sky"]].drop_duplicates("key"), on="key", how="left")
    env["wdeg"] = env.winddir.map({"tocf": 0, "torf": 45, "tolf": -45, "ltor": 90, "rtol": -90, "fromcf": 180,
                                   "fromlf": 135, "fromrf": -135})
    env["wspd"] = np.where(env.sky == "dome", 0, pd.to_numeric(env.windspeed, errors="coerce").clip(0, 60))
    env.loc[env.wdeg.isna(), "wspd"] = 0
    env["wdeg"] = env.wdeg.fillna(0)
    print("wind matched share", env.windspeed.notna().mean())
    wx = []
    for f in Path("data/raw/mlb/weather").glob("*.json"):
        season, venue = f.stem.split("_")
        js = json.loads(f.read_text())
        h = js["hourly"]
        t = pd.to_datetime(h["time"]) - pd.Timedelta(seconds=js["utc_offset_seconds"])
        wx.append(pd.DataFrame({"venue": venue, "hour": t, "temp": h["temperature_2m"], "press": h["surface_pressure"],
                                "rh": h["relative_humidity_2m"]}))
    env["hour"] = (pd.to_datetime(env.start).dt.tz_localize(None) + pd.Timedelta("1h")).dt.floor("h")
    env = env.merge(pd.concat(wx).drop_duplicates(["venue", "hour"]), on=["venue", "hour"], how="left")
    b = b.merge(env[["game_pk", "venue", "temp", "press", "rh", "wdeg", "wspd"]], on="game_pk")
    pv = b.rh / 100 * 611.2 * np.exp(17.62 * b.temp / (243.12 + b.temp))
    b["rho"] = (b.press * 100 - pv) / (287.058 * (b.temp + 273.15)) + pv / (461.5 * (b.temp + 273.15))
    b["ev"], b["la"] = b.launch_speed.astype(float), b.launch_angle.astype(float)
    b["phi"] = np.degrees(np.arctan2(b.hc_x.astype(float) - 125.42, 198.27 - b.hc_y.astype(float)))
    b["vcode"] = pd.factorize(b.venue)[0]
    rad = np.radians(b.wdeg - b.phi)
    b["w_along"], b["w_cross"] = b.wspd * np.cos(rad), b.wspd * np.sin(rad)
    y = (b.events == "home_run").astype(int).to_numpy()
    tr = (b.season <= 2022).to_numpy()
    te = (b.season >= 2024).to_numpy()
    out = {}
    for n, cols in (("geom", ["ev", "la", "phi", "vcode"]), ("geom_air", ["ev", "la", "phi", "vcode", "rho"]),
                    ("geom_air_wind", ["ev", "la", "phi", "vcode", "rho", "w_along", "w_cross"])):
        m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08, min_child_weight=50, n_jobs=2, random_state=1,
                          tree_method="hist").fit(b.loc[tr, cols], y[tr])
        out[n] = logloss(y[te], m.predict_proba(b.loc[te, cols])[:, 1])
    for n in ("geom_air", "geom_air_wind"):
        d = out[n] - out["geom"]
        show(f"MLB-E06 HR: {n} over EV/LA/spray/park-id", cluster_test(d, b.game_date[te].astype(str)))
        print("     by season:", pd.Series(d).groupby(b.season.to_numpy()[te]).mean().round(5).to_dict())


if __name__ == "__main__":
    for name in sys.argv[1:] or ["ncaam", "nbatotal", "nbaplayer", "nflgames", "nflplayers", "mlbruns", "mlbpa", "mlbhr"]:
        print(f"\n#### {name}", flush=True)
        globals()[name]()
