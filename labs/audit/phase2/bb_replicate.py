"""Independent reimplementation of BB-E09/E10/E15 (player) and BB-E17/E18 (team). No lab feature or model code.

`uv run python -m labs.audit.phase2.bb_replicate`  (imports only the auditor's Phase I labs.audit.nba and stats)
Player: sklearn HistGradientBoosting with teammate-absence features vs a shrunk-rate x linear-minutes model that
shares nothing but the inputs; official report >= 60 min before tip; unconditional targets.
Team: roster strength (expected minutes x shrunk game-score rate) added to Elo + context + injury adjustment."""
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

from labs.audit import nba as A
from labs.audit.stats import logloss, cluster_test

CUT = pd.Timedelta("60min")
CODE = {None: 0, "Out": 1, "Doubtful": 2, "Questionable": 3, "Probable": 4, "Available": 5}
TEST, VAL = [2025, 2026, 2027], [2023, 2024]


def raw_boxes(ids):
    cols = ["game_id", "team_id", "athlete_id", "athlete_display_name", "minutes", "points", "starter", "rebounds",
            "assists", "steals", "blocks", "turnovers", "field_goals_attempted", "free_throws_attempted"]
    p = pd.concat([pd.read_parquet(A.RAW + f"espn_nba_player_boxscores/player_box_{y}.parquet", columns=cols)
                   for y in range(2012, 2028)])
    p["game_id"] = p.game_id.astype("int64")
    for c in cols[4:]:
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0).astype(float)
    p = p[p.game_id.isin(ids) & (p.minutes > 0) & p.athlete_id.notna()]
    p["gs"] = (p.points + 0.3 * p.rebounds + 0.7 * p.assists + p.steals + 0.7 * p.blocks - p.turnovers
               - 0.7 * p.field_goals_attempted - 0.3 * p.free_throws_attempted)
    out = {}
    for (g, t), d in p.groupby(["game_id", "team_id"]):
        out[(g, int(t))] = [(int(a), A.norm_name(n), float(m), float(pt), float(s), float(gs)) for a, n, m, pt, s, gs in
                            zip(d.athlete_id, d.athlete_display_name, d.minutes, d.points, d.starter, d.gs)]
    return out


def build(g, box, rep):
    pl, by_name = {}, defaultdict(set)
    teams = defaultdict(lambda: {"season": None, "games": deque(maxlen=10), "last": None})
    rows, team_rows = [], []
    for day, block in g[g.season >= 2012].groupby("day", sort=True):
        d = pd.Timestamp(day)
        for x in block.itertuples():
            trow = {"game_id": x.game_id}
            for side, t in (("h", int(x.home_id)), ("a", int(x.away_id))):
                T = teams[t]
                if T["season"] != x.season:
                    T.update(season=x.season, games=deque(maxlen=10), last=None)
                cut = np.datetime64((x.tip - CUT).tz_convert("UTC").tz_localize(None))
                snap = A.snapshot(rep.get((day, t), []), cut)
                listed = snap or {}
                cand = {a for gm in T["games"] for a in gm if pl[a]["team"] == t}
                for nm in listed:
                    if by_name.get(nm) and not any(pl[a]["name"] == nm for a in cand):
                        cand.add(max(by_name[nm], key=lambda a: (pl[a]["team"] == t, pl[a]["day"])))
                feats = []
                for a in cand:
                    s = pl[a]
                    played = [a in gm for gm in T["games"]][::-1]
                    st = CODE[listed.get(s["name"])]
                    miss = next((i for i, v in enumerate(played) if v), len(played))
                    share3 = float(np.mean(played[:3])) if played else 0.0
                    q = {1: 0.0, 2: 0.03, 3: 0.53, 4: 0.92, 5: 0.85}.get(st, 0.3 + 0.65 * share3)
                    feats.append({"game_id": x.game_id, "athlete_id": a, "team_id": t, "season": x.season, "day": day,
                                  "em": s["em"], "slow": s["slow"], "last": s["last"], "ste": s["st"], "n": s["n"],
                                  "miss": miss, "share3": share3, "share10": float(np.mean(played)) if played else 0.0,
                                  "gap": min((d - s["day"]).days, 400), "status": st, "sub": int(snap is not None),
                                  "rest": min((d - T["last"]).days - 1, 5) if T["last"] is not None else 5,
                                  "new": int(s["team"] != t), "home": int(side == "h"), "po": int(x.season_type != 2),
                                  "q": q, "rmin": s["m"], "rpts": s["p"], "rgs": s["gs"]})
                tot = sum(f["em"] * f["q"] for f in feats)
                gone = sum(f["em"] * f["share3"] for f in feats)
                for f in feats:
                    f["vac"] = sum(o["em"] * (1 - o["q"]) for o in feats) - f["em"] * (1 - f["q"])
                    f["newvac"] = gone - tot - f["em"] * (f["share3"] - f["q"])
                    f["ahead"] = sum(o["em"] * o["q"] for o in feats if o["em"] > f["em"]) / 48
                rows += feats
                # roster strength: expected minutes scaled to 240, times shrunk game score per minute
                w = np.array([f["em"] * f["q"] for f in feats])
                r = np.array([(f["rgs"] + 0.2 * 300) / (f["rmin"] + 300) for f in feats])
                recent = np.array([f["em"] * f["share10"] for f in feats])
                lvl = float(240 * (w @ r) / max(w.sum(), 1)) if len(w) else 48.0
                base = float(240 * (recent @ r) / max(recent.sum(), 1)) if len(w) else 48.0
                trow[side + "lvl"], trow[side + "dlt"], trow[side + "exp"] = lvl, lvl - base, float(w.sum())
            team_rows.append(trow)
        for x in block.itertuples():
            for t in (int(x.home_id), int(x.away_id)):
                tonight = box.get((x.game_id, t))
                if not tonight:
                    continue
                for a, nm, mn, pts, start, gs in tonight:
                    s = pl.get(a)
                    if s is None:
                        s = pl[a] = {"em": mn, "slow": mn, "st": start, "n": 0, "m": 0.0, "p": 0.0, "gs": 0.0, "name": nm}
                        by_name[nm].add(a)
                    s["em"] += 0.3 * (mn - s["em"])
                    s["slow"] += 0.1 * (mn - s["slow"])
                    s["st"] += 0.2 * (start - s["st"])
                    s.update(last=mn, team=t, day=d, n=s["n"] + 1, m=0.97 * s["m"] + mn, p=0.97 * s["p"] + pts,
                             gs=0.985 * s["gs"] + gs)
                teams[t]["games"].append({z[0] for z in tonight})
                teams[t]["last"] = d
    f = pd.DataFrame(rows)
    y = pd.DataFrame([(gid, a, mn, pts) for (gid, t), v in box.items() for a, _, mn, pts, _, _ in v],
                     columns=["game_id", "athlete_id", "min", "pts"])
    f = f.merge(y, on=["game_id", "athlete_id"], how="left").fillna({"min": 0.0, "pts": 0.0})
    f["played"] = (f["min"] > 0).astype(int)
    return f, pd.DataFrame(team_rows)


def nodes_from(mhat_tr, y_tr, mhat_te, q=21):
    edges = np.quantile(mhat_tr, np.linspace(0, 1, 11))[1:-1]
    lv = (np.arange(q) + 0.5) / q
    table = np.stack([np.quantile((y_tr - mhat_tr)[np.digitize(mhat_tr, edges) == i], lv) for i in range(10)])
    return np.clip(mhat_te[:, None] + table[np.digitize(mhat_te, edges)], 0.5, 58)


def disp(y, mu):
    grid = np.geomspace(1, 200, 40)
    mu = np.clip(mu, 1e-3, None)
    return float(grid[np.argmax([nbinom.logpmf(y, r, r / (r + mu)).sum() for r in grid])])


def crps_count(y, rate, nodes, size, pp, K=75):
    out = np.zeros(len(y))
    k = np.arange(K)
    for i in range(0, len(y), 2000):
        mu = np.clip(rate[i:i + 2000, None] * nodes[i:i + 2000], 1e-4, None)
        cdf = nbinom.cdf(k[None, None, :], size, (size / (size + mu))[:, :, None]).mean(axis=1)
        cdf = (1 - pp[i:i + 2000])[:, None] + pp[i:i + 2000, None] * cdf
        out[i:i + 2000] = ((cdf - (k[None, :] >= y[i:i + 2000, None])) ** 2).sum(axis=1)
    return out


def crps_minutes(y, nodes, pp):
    grid = np.arange(0.25, 58.5, 0.5)
    out = np.zeros(len(y))
    for i in range(0, len(y), 5000):
        cdf = (nodes[i:i + 5000, :, None] <= grid[None, None, :]).mean(axis=1)
        cdf = (1 - pp[i:i + 5000])[:, None] + pp[i:i + 5000, None] * cdf
        out[i:i + 5000] = ((cdf - (grid[None, :] >= y[i:i + 5000, None])) ** 2).sum(axis=1) * 0.5
    return out


SIMPLE = ["em", "slow", "last", "ste", "miss", "share10"]
HIST = ["em", "slow", "last", "ste", "n", "miss", "share3", "share10", "gap", "rest", "new", "home", "po"]
FULL = HIST + ["status", "sub", "vac", "newvac", "ahead"]


def player(f):
    kw = dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=1)
    f["rate"] = (f.rpts + 25 * 0.45) / (f.rmin + 25)
    res = []
    for s in VAL + TEST:
        st_tr = f[(f.season >= 2019) & (f.season < s)]
        te = f[f.season == s]
        pl = f[(f.season >= 2015) & (f.season < s) & (f.played == 1)]
        lc = ["status1", "status2", "status3", "status4", "status5", "sub", "share3", "share10", "miss"]

        def dummies(d):
            return np.column_stack([(d.status == i) for i in range(1, 6)] + [d[c] for c in lc[5:]]).astype(float)
        p0 = LogisticRegression(max_iter=3000).fit(dummies(st_tr), st_tr.played).predict_proba(dummies(te))[:, 1]
        p1 = HistGradientBoostingClassifier(**kw).fit(st_tr[FULL], st_tr.played).predict_proba(te[FULL])[:, 1]
        y_min = pl["min"].to_numpy()
        lin = LinearRegression().fit(pl[SIMPLE], y_min)
        gbm = HistGradientBoostingRegressor(**kw).fit(pl[FULL], y_min)
        n0 = nodes_from(lin.predict(pl[SIMPLE]), y_min, np.clip(lin.predict(te[SIMPLE]), 1, 44))
        n1 = nodes_from(gbm.predict(pl[FULL]), y_min, np.clip(gbm.predict(te[FULL]), 1, 44))
        r0_tr, r0 = pl.rate.to_numpy(), te.rate.to_numpy()
        X = lambda d, mh: np.column_stack([d[FULL].to_numpy(float), d.rate.to_numpy(), mh])
        boost = HistGradientBoostingRegressor(loss="poisson", **kw)
        boost.fit(X(pl, gbm.predict(pl[FULL])), pl.pts.to_numpy() / y_min, sample_weight=y_min)
        r1_tr = np.clip(boost.predict(X(pl, gbm.predict(pl[FULL]))), 1e-4, 3)
        r1 = np.clip(boost.predict(X(te, np.clip(gbm.predict(te[FULL]), 1, 44))), 1e-4, 3)
        y = te.pts.to_numpy()
        yp = pl.pts.to_numpy()
        res.append(pd.DataFrame({
            "season": s, "day": te.day.to_numpy(), "game_id": te.game_id.to_numpy(), "athlete_id": te.athlete_id.to_numpy(),
            "ll0": logloss(te.played.to_numpy(float), p0), "ll1": logloss(te.played.to_numpy(float), p1),
            "min0": crps_minutes(te["min"].to_numpy(), n0, p1), "min1": crps_minutes(te["min"].to_numpy(), n1, p1),
            "pts0": crps_count(y, r0, n0, disp(yp, r0_tr * y_min), p1),
            "pts1": crps_count(y, r1, n1, disp(yp, r1_tr * y_min), p1)}))
        print("season", s, "done", flush=True)
    d = pd.concat(res).drop_duplicates(["game_id", "athlete_id"])
    out = {}
    for eid, a, b in (("BB-E09", "ll0", "ll1"), ("BB-E10", "pts0", "pts1"), ("BB-E15", "min0", "min1")):
        t = d[d.season.isin(TEST)]
        c = cluster_test((t[b] - t[a]).to_numpy(), t.day, n_boot=4000)
        c.update(baseline=float(t[a].mean()), primary=float(t[b].mean()),
                 by_season={int(k): float(v) for k, v in (t[b] - t[a]).groupby(t.season).mean().items()})
        out[eid] = c
        print(eid, c, flush=True)
    return out


def team(g, box, rep, tr_rows):
    f = A.features(g, box_small(box), rep, {"60m": CUT}).merge(tr_rows, on="game_id", how="inner")
    f["margin"] = f.home_score - f.away_score
    f["win"] = (f.margin > 0).astype(float)
    for k in ("rest", "b2b", "g7", "pd", "l10", "lag"):
        f["d_" + k] = f["h" + k] - f["a" + k]
    for k in ("lvl", "dlt", "exp"):
        f["d_" + k] = f["h" + k] - f["a" + k]
    f["d_min"] = f["hmin_60m"] - f["amin_60m"]
    f["d_pts"] = f["hpts_60m"] - f["apts_60m"]
    ctx = ["elo", "hfa", "lg_hfa", "d_rest", "hb2b", "ab2b", "d_g7", "d_pd", "d_l10", "d_lag"]
    base, prim = ctx + ["d_min", "d_pts"], ctx + ["d_min", "d_pts", "d_lvl", "d_dlt", "d_exp"]
    out = {}
    for eid, binary, target in (("BB-E17", True, "win"), ("BB-E18", False, "margin")):
        for label, b in (("over_context", ctx), ("over_injury_adjustment", base)):
            pb, sb = A.walk(f, b, target, TEST, 2019, binary)
            pp, sp = A.walk(f, prim, target, TEST, 2019, binary)
            t = f.season.isin(TEST).to_numpy()
            y = f[target].to_numpy(float)[t]
            diff = (logloss(y, pp[t]) - logloss(y, pb[t])) if binary else (A.crps(y, pp[t], sp[t]) - A.crps(y, pb[t], sb[t]))
            c = cluster_test(diff, f.day.to_numpy()[t], n_boot=4000)
            c["by_season"] = {int(k): float(v) for k, v in pd.Series(diff).groupby(f.season.to_numpy()[t]).mean().items()}
            out.setdefault(eid, {})[label] = c
            print(eid, label, c, flush=True)
    return out


def box_small(box):
    return {k: [(a, n, m, p) for a, n, m, p, _, _ in v] for k, v in box.items()}


def main():
    g = A.games()
    box = raw_boxes(set(g.game_id))
    rep = A.reports(g)
    f, tr_rows = build(g, box, rep)
    print("player rows", len(f), flush=True)
    out = {"team": team(g, box, rep, tr_rows), "player": player(f)}
    Path("labs/audit/phase2/bb_replicate.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
