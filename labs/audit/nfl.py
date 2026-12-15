"""Independent re-implementation: NFL injury-report gain (INT-E01/E02) and starting-QB gain (NFL-E04).

No lab code is imported. `uv run python -m labs.audit.nfl`
"""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from labs.audit.stats import logloss, crps, cluster_test, show

D = "data/raw/nfl/"
TEAM = {"SD": "LAC", "STL": "LA", "OAK": "LV", "SL": "LA", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
W = {"Out": 1.0, "Doubtful": 0.85, "Questionable": 0.25, "Probable": 0.05}


def games():
    g = pd.read_csv(D + "games.csv")
    g = g[g.season >= 2006].copy()
    g["home_team"], g["away_team"] = g.home_team.replace(TEAM), g.away_team.replace(TEAM)
    g["ko"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    return g.sort_values(["ko", "game_id"]).reset_index(drop=True)


def qb_logs():
    p = pd.concat([pd.read_parquet(D + f"play_by_play_{y}.parquet",
                                   columns=["game_id", "passer_id", "qb_dropback", "qb_epa"]) for y in range(2006, 2027)])
    p = p[(p.qb_dropback == 1) & p.passer_id.notna() & p.qb_epa.notna()]
    out = defaultdict(list)
    for (g, q), d in p.groupby(["game_id", "passer_id"]):
        out[g].append((q, float(d.qb_epa.sum()), len(d)))
    return out


def base_features(g):
    """Own Elo, trailing point differential and starting-QB value (listed and previous-game starter)."""
    elo, season = defaultdict(lambda: 1500.0), None
    pdiff = defaultdict(lambda: deque(maxlen=8))
    qb = {}  # id -> [epa, dropbacks]
    team_q, last_qb = {}, {}
    logs = qb_logs()
    rows = []

    def val(q):
        e, n = qb.get(q, (0.0, 0.0))
        return (e - 0.08 * 200) / (n + 200)

    for x in g.itertuples():
        if x.season != season:
            season = x.season
            for t in list(elo):
                elo[t] = 1500 + 0.67 * (elo[t] - 1500)
        row = {"game_id": x.game_id}
        neutral = x.location == "Neutral"
        d = elo[x.home_team] - elo[x.away_team] + (0 if neutral else 45)
        row["elo"], row["home"] = d / 100, float(not neutral)
        sides = (("h", x.home_team, x.home_qb_id), ("a", x.away_team, x.away_qb_id))
        for s, t, q in sides:
            prev = last_qb.get(t)
            q = q if isinstance(q, str) else prev
            v = val(q)
            avg = team_q.get(t, v)
            row[s + "pd"] = sum(pdiff[t]) / (len(pdiff[t]) + 4)
            row[s + "qv"], row[s + "qd"] = v, v - avg
            pv = val(prev) if prev else v
            row[s + "pqv"], row[s + "pqd"] = pv, pv - avg
        rows.append(row)
        if np.isnan(x.result):
            continue
        e = 1 / (1 + 10 ** (-d / 400))
        sc = 0.5 if x.result == 0 else float(x.result > 0)
        mult = 1.0 if x.result == 0 else np.log1p(abs(x.result)) * 2.2 / (2.2 + 0.001 * (d if x.result > 0 else -d))
        elo[x.home_team] += 20 * mult * (sc - e)
        elo[x.away_team] -= 20 * mult * (sc - e)
        for (s, t, q), m in zip(sides, (x.result, -x.result)):
            pdiff[t].append(m)
            if isinstance(q, str):
                team_q[t] = 0.8 * team_q.get(t, val(q)) + 0.2 * val(q)
                last_qb[t] = q
        for q, epa, n in logs.get(x.game_id, []):
            e0, n0 = qb.get(q, (0.0, 0.0))
            qb[q] = (0.97 * e0 + epa, 0.97 * n0 + n)
    f = g.merge(pd.DataFrame(rows), on="game_id")
    for k in ("pd", "qv", "qd", "pqv", "pqd"):
        f["d_" + k] = f["h" + k] - f["a" + k]
    f["rest"] = (f.home_rest - f.away_rest).clip(-7, 7) / 7
    return f


def injury_features(f, lead_hours):
    I = D + "intelligence/"
    inj = pd.concat([pd.read_parquet(I + f"injuries_{y}.parquet") for y in range(2013, 2025)])
    inj["team"] = inj.team.replace(TEAM)
    inj = inj[inj.report_status.isin(list(W))].copy()
    inj["ts"] = pd.to_datetime(inj.date_modified, utc=True, errors="coerce")
    sn = pd.concat([pd.read_parquet(I + f"snap_counts_new_{y}.parquet") for y in range(2012, 2025)]).dropna(subset=["gsis_id"])
    sn["team"] = sn.team.replace(TEAM)
    sn = sn.merge(f[["game_id", "ko"]], on="game_id")
    hist = {p: list(zip(d.ko, d.offense_pct, d.defense_pct, d.game_id)) for p, d in sn.sort_values("ko").groupby("gsis_id")}
    tg = defaultdict(list)
    for x in f.itertuples():
        tg[x.home_team].append((x.ko, x.game_id))
        tg[x.away_team].append((x.ko, x.game_id))
    look = {}
    for x in f.itertuples():
        look[(x.season, x.week, x.home_team)] = (x.game_id, x.ko)
        look[(x.season, x.week, x.away_team)] = (x.game_id, x.ko)
    agg = defaultdict(lambda: np.zeros(3))  # qb, skill/line, defence
    for r in inj.itertuples():
        hit = look.get((r.season, r.week, r.team))
        if hit is None or pd.isna(r.ts):
            continue
        gid, ko = hit
        if not r.ts < ko - pd.Timedelta(hours=lead_hours):
            continue
        prior = [h for h in hist.get(r.gsis_id, []) if h[0] < ko and h[0] > ko - pd.Timedelta(days=400)][-4:]
        if not prior:
            continue
        o, d = np.mean([h[1] for h in prior]), np.mean([h[2] for h in prior])
        last = [g for k, g in tg[r.team] if k < ko][-4:]
        fresh = np.mean([g in {h[3] for h in prior} for g in last]) if last else 0.0
        j = 0 if r.position == "QB" else (1 if o >= d else 2)
        agg[(gid, r.team)][j] += W[r.report_status] * (o if j < 2 else d) * fresh
    for j, c in enumerate(("iq", "io", "idf")):
        f["d_" + c] = [agg[(x.game_id, x.home_team)][j] - agg[(x.game_id, x.away_team)][j] for x in f.itertuples()]
    return f


def walk(f, cols, y, ok, seasons, first, binary):
    mu, sd = np.full(len(f), np.nan), np.full(len(f), np.nan)
    X = f[cols].to_numpy(float)
    for s in seasons:
        tr = ((f.season >= first) & (f.season < s)).to_numpy() & ok
        te = (f.season == s).to_numpy()
        sc = StandardScaler().fit(X[tr])
        if binary:
            m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
            mu[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
        else:
            m = Ridge(alpha=3.0).fit(sc.transform(X[tr]), y[tr])
            mu[te] = m.predict(sc.transform(X[te]))
            sd[te] = np.std(y[tr] - m.predict(sc.transform(X[tr])))
    return mu, sd


def compare(f, label, base, prim, first, seasons, binary=True):
    res = f.result.to_numpy(float)
    done = np.isfinite(res)
    y = (res > 0).astype(float) if binary else res
    ok = done & (res != 0) if binary else done
    pb, sb = walk(f, base, y, ok, seasons, first, binary)
    pp, sp = walk(f, prim, y, ok, seasons, first, binary)
    t = ok & f.season.isin(seasons).to_numpy()
    diff = logloss(y[t], pp[t]) - logloss(y[t], pb[t]) if binary else crps(y[t], pp[t], sp[t]) - crps(y[t], pb[t], sb[t])
    show(label, cluster_test(diff, f.gameday.to_numpy()[t]))
    print("     by season:", pd.Series(diff).groupby(f.season.to_numpy()[t]).mean().round(4).to_dict())


def main():
    g = games()
    f = base_features(g)
    elo = ["elo", "home"]
    rich = elo + ["rest", "d_pd", "d_qv", "d_qd"]
    test = range(2022, 2027)
    print("--- starting-QB value (NFL-E04), test 2022-2026")
    compare(f, "QB (listed starter) over Elo", elo, elo + ["d_qd"], 2007, test)
    compare(f, "QB level+change (listed) over Elo", elo, elo + ["d_qv", "d_qd"], 2007, test)
    compare(f, "QB (previous-game starter, no announcement) over Elo", elo, elo + ["d_pqd"], 2007, test)
    compare(f, "QB (listed) over Elo+rest+point diff", elo + ["rest", "d_pd"], rich, 2007, test)
    compare(f, "QB (listed) over Elo, validation 2018-2021", elo, elo + ["d_qd"], 2007, range(2018, 2022))
    market = []
    imp = lambda m: np.where(m < 0, -m / (-m + 100), 100 / (m + 100))
    ph, pa = imp(f.home_moneyline.to_numpy(float)), imp(f.away_moneyline.to_numpy(float))
    p = ph / (ph + pa)
    f["mkt"] = np.where(np.isfinite(p), np.log(p / (1 - p)), 0.0)
    for lead in (0, 24, 72):
        f2 = injury_features(f.copy(), lead)
        inj = ["d_iq", "d_io", "d_idf"]
        base = elo + ["rest"]
        print(f"--- injury reports stamped more than {lead} h before kickoff, test 2022-2024")
        yrs = range(2022, 2025)
        compare(f2, "injury over Elo+rest (win)", base, base + inj, 2013, yrs)
        compare(f2, "injury over Elo+rest (margin CRPS)", base, base + inj, 2013, yrs, binary=False)
        compare(f2, "injury over Elo+rest+point diff+QB (win)", rich, rich + inj, 2013, yrs)
        compare(f2, "injury over Elo+rest+point diff+QB (margin CRPS)", rich, rich + inj, 2013, yrs, binary=False)
        compare(f2, "injury over closing market (win)", ["mkt"], ["mkt"] + inj, 2013, yrs)
        if lead == 0:
            compare(f2, "injury over Elo+rest, validation 2019-2021 (win)", base, base + inj, 2013, range(2019, 2022))


if __name__ == "__main__":
    main()
