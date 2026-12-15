"""Independent re-implementation: NBA team win/margin gain (BB-E01/E02) and injury-report gain (BB-E08, INT-E03).

No lab code is imported. ESPN schedules + ESPN player box scores + the injury-report archive; players matched by
normalised name, teams by display name. `uv run python -m labs.audit.nba`
"""
import unicodedata
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from labs.audit.stats import logloss, crps, cluster_test, show

RAW = "data/raw/nba/"
W = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.4, "Probable": 0.1, "Available": 0.0}


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = "".join(c for c in s.replace("-", " ") if c.isalpha() or c == " ")
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def games():
    out = []
    for y in range(2004, 2028):
        d = pd.read_parquet(RAW + f"espn_nba_schedules/nba_schedule_{y}.parquet")
        cols = ["game_id", "season", "season_type", "date", "home_id", "away_id", "home_score", "away_score",
                "status_type_completed", "neutral_site", "home_display_name", "away_display_name"]
        out.append(d[cols])
    g = pd.concat(out).drop_duplicates("game_id")
    for c in ("home_id", "away_id", "home_score", "away_score", "game_id", "season_type"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g[g.home_id.between(1, 30) & g.away_id.between(1, 30) & g.season_type.isin([2, 3, 5])]
    g = g[g.status_type_completed.fillna(False).astype(bool) & (g.home_score > 0) & (g.home_score != g.away_score)]
    g["tip"] = pd.to_datetime(g.date, utc=True, format="ISO8601")
    g["day"] = g.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    g["neutral"] = g.neutral_site.fillna(False).astype(bool) | ((g.season == 2020) & (g.day >= "2020-07-01"))
    return g.sort_values(["tip", "game_id"]).reset_index(drop=True)


def boxes(ids):
    cols = ["game_id", "team_id", "athlete_id", "athlete_display_name", "minutes", "points"]
    p = pd.concat([pd.read_parquet(RAW + f"espn_nba_player_boxscores/player_box_{y}.parquet", columns=cols)
                   for y in range(2004, 2028)])
    p["game_id"] = p.game_id.astype("int64")
    p["minutes"] = pd.to_numeric(p.minutes, errors="coerce").fillna(0)
    p["points"] = pd.to_numeric(p.points, errors="coerce").fillna(0)
    p = p[p.game_id.isin(ids) & (p.minutes > 0) & p.athlete_id.notna()]
    out = {}
    for (g, t), d in p.groupby(["game_id", "team_id"]):
        out[(g, int(t))] = [(int(a), norm_name(n), float(m), float(pt)) for a, n, m, pt in
                            zip(d.athlete_id, d.athlete_display_name, d.minutes, d.points)]
    return out


def reports(g):
    r = pd.concat([pd.read_parquet(RAW + f"nba_stats_injury_report/injury_report_{y}.parquet",
                                   columns=["report_datetime", "game_date", "team", "report_player_name",
                                            "current_status"]) for y in range(2019, 2028)])
    r = r.dropna(subset=["team", "report_datetime"])
    r["ts"] = pd.to_datetime(r.report_datetime).dt.tz_localize("America/New_York", ambiguous="NaT",
                                                               nonexistent="NaT").dt.tz_convert("UTC")
    r["day"] = pd.to_datetime(r.game_date).dt.strftime("%Y-%m-%d")
    name2id = {}
    for side in ("home", "away"):
        for i, n in zip(g[f"{side}_id"], g[f"{side}_display_name"]):
            name2id[norm_name(n)] = int(i)
    name2id["los angeles clippers"] = name2id.get("la clippers")
    r["team_id"] = r.team.map(lambda s: name2id.get(norm_name(s)))
    r = r.dropna(subset=["ts", "team_id"])
    by = defaultdict(list)
    for day, t, ts, nm, st in zip(r.day, r.team_id, r.ts.values, r.report_player_name, r.current_status):
        by[(day, int(t))].append((ts, nm, st))
    return by


def snapshot(rows, cutoff):
    """{name: status} from the latest report stamped at or before `cutoff` (numpy datetime64), else None."""
    ok = [x for x in rows if x[0] <= cutoff]
    if not ok:
        return None
    last = max(x[0] for x in ok)
    out = {}
    for ts, nm, st in ok:
        if ts == last and isinstance(nm, str) and st in W:
            fam, _, first = nm.partition(",")
            out[norm_name(f"{first} {fam}")] = st
    return out


def features(g, box, rep, cutoffs):
    elo_r, season = defaultdict(lambda: 1500.0), None
    hist = defaultdict(lambda: {"dates": deque(maxlen=8), "md": [], "games": deque(maxlen=10)})
    pl = defaultdict(lambda: deque(maxlen=10))  # athlete -> recent (minutes, points)
    team_of, home_margins = {}, deque(maxlen=1200)
    rows, q_check = [], defaultdict(list)
    for day, block in g.groupby("day", sort=True):
        if block.season.iloc[0] != season:
            season = block.season.iloc[0]
            for t in list(elo_r):
                elo_r[t] = 1500 + 0.75 * (elo_r[t] - 1500)
            for h in hist.values():
                h.update(dates=deque(maxlen=8), md=[], games=deque(maxlen=10))
        d = pd.Timestamp(day)
        for x in block.itertuples():
            row = {"game_id": x.game_id, "hfa": 0.0 if x.neutral else 1.0,
                   "lg_hfa": 0.0 if x.neutral else float(np.mean(home_margins)) if home_margins else 3.0}
            row["elo"] = (elo_r[x.home_id] - elo_r[x.away_id] + (0 if x.neutral else 70)) / 100
            for s, t in (("h", x.home_id), ("a", x.away_id)):
                t = int(t)
                h = hist[t]
                rest = min((d - h["dates"][-1]).days - 1, 4) if h["dates"] else 4
                row[s + "rest"], row[s + "b2b"] = rest, float(rest == 0)
                row[s + "g7"] = sum((d - z).days <= 6 for z in h["dates"])
                row[s + "pd"] = sum(h["md"]) / (len(h["md"]) + 5)
                row[s + "l10"] = sum(h["md"][-10:]) / (len(h["md"][-10:]) + 3)
                roster = {a: n for gm in h["games"] for a, n in gm if team_of.get(a) == t}
                val = {a: (np.mean([m for m, _ in pl[a]]), np.mean([p for _, p in pl[a]])) for a in roster}
                if h["games"]:
                    mins = [sum(val[a][0] for a, _ in gm if a in val) for gm in h["games"]]
                    row[s + "lag"] = (mins[-1] - np.mean(mins)) / 48
                else:
                    row[s + "lag"] = 0.0
                share = {a: np.mean([a in {z for z, _ in gm} for gm in h["games"]]) for a in roster}
                for lab, before in cutoffs.items():
                    cut = np.datetime64((x.tip - before).tz_convert("UTC").tz_localize(None))
                    snap = snapshot(rep.get((day, t), []), cut)
                    mn = pt = 0.0
                    if snap is not None:
                        for a, nm in roster.items():
                            w = W.get(snap.get(nm), 0.0)
                            mn += w * val[a][0] * share[a] / 48
                            pt += w * val[a][1] * share[a] / 10
                    row[f"{s}min_{lab}"], row[f"{s}pts_{lab}"] = mn, pt
                    row[f"{s}has_{lab}"] = float(snap is not None)
                    if snap is not None and lab == "60m":
                        tonight = {n for _, n, _, _ in box.get((x.game_id, t), [])}
                        for a, nm in roster.items():
                            if nm in snap:
                                q_check[snap[nm]].append(nm in tonight)
            rows.append(row)
        for x in block.itertuples():
            m = x.home_score - x.away_score
            diff = elo_r[x.home_id] - elo_r[x.away_id] + (0 if x.neutral else 70)
            y = float(m > 0)
            mult = (abs(m) + 3) ** 0.8 / max(7.5 + 0.006 * (diff if y else -diff), 1.0)
            delta = 20 * mult * (y - 1 / (1 + 10 ** (-diff / 400)))
            elo_r[x.home_id] += delta
            elo_r[x.away_id] -= delta
            if not x.neutral:
                home_margins.append(m)
            for t, mm in ((int(x.home_id), m), (int(x.away_id), -m)):
                h = hist[t]
                h["dates"].append(d)
                h["md"].append(mm)
                tonight = box.get((x.game_id, t))
                if tonight:
                    for a, n, mn, pt in tonight:
                        pl[a].append((mn, pt))
                        team_of[a] = t
                    h["games"].append([(a, n) for a, n, _, _ in tonight])
    print("share who played, by status in the report >=60 min pre-tip:",
          {k: (round(float(np.mean(v)), 3), len(v)) for k, v in q_check.items()})
    return g.merge(pd.DataFrame(rows), on="game_id")


def walk(f, cols, target, seasons, first, binary):
    out, sd = np.full(len(f), np.nan), np.full(len(f), np.nan)
    X = f[cols].to_numpy(float)
    y = f[target].to_numpy(float)
    for s in seasons:
        tr = ((f.season >= first) & (f.season < s)).to_numpy()
        te = (f.season == s).to_numpy()
        sc = StandardScaler().fit(X[tr])
        if binary:
            m = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
            out[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
        else:
            m = Ridge(alpha=3.0).fit(sc.transform(X[tr]), y[tr])
            out[te] = m.predict(sc.transform(X[te]))
            sd[te] = np.std(y[tr] - m.predict(sc.transform(X[tr])))
    return out, sd


def compare(f, label, base, prim, first, binary, seasons=range(2023, 2028)):
    target = "win" if binary else "margin"
    pb, sb = walk(f, base, target, seasons, first, binary)
    pp, sp = walk(f, prim, target, seasons, first, binary)
    t = f.season.isin(seasons).to_numpy()
    y = f[target].to_numpy(float)[t]
    diff = (logloss(y, pp[t]) - logloss(y, pb[t])) if binary else (crps(y, pp[t], sp[t]) - crps(y, pb[t], sb[t]))
    show(label, cluster_test(diff, f.day.to_numpy()[t]))
    print("     by season:", pd.Series(diff).groupby(f.season.to_numpy()[t]).mean().round(4).to_dict())


def main():
    g = games()
    box = boxes(set(g.game_id))
    rep = reports(g)
    cuts = {"60m": pd.Timedelta("60min"), "6h": pd.Timedelta("6h"), "24h": pd.Timedelta("24h")}
    f = features(g, box, rep, cuts)
    f["margin"] = f.home_score - f.away_score
    f["win"] = (f.margin > 0).astype(float)
    for k in ("rest", "b2b", "g7", "pd", "l10", "lag"):
        f["d_" + k] = f["h" + k] - f["a" + k]
    for lab in cuts:
        f["d_min_" + lab] = f["hmin_" + lab] - f["amin_" + lab]
        f["d_pts_" + lab] = f["hpts_" + lab] - f["apts_" + lab]
    ctx = ["d_rest", "hb2b", "ab2b", "d_g7", "d_pd", "d_l10", "d_lag"]
    base = ["elo", "hfa"]
    for binary, name in ((True, "BB-E01 win log loss"), (False, "BB-E02 margin CRPS")):
        compare(f, f"{name}: context vs own Elo", base, base + ctx, 2006, binary)
        compare(f, f"{name}: context vs Elo + trailing league HFA", base + ["lg_hfa"], base + ["lg_hfa"] + ctx, 2006, binary)
        compare(f, f"{name}: rest only", base, base + ["d_rest", "hb2b", "ab2b", "d_g7"], 2006, binary)
        for lab in cuts:
            inj = ["d_min_" + lab, "d_pts_" + lab]
            compare(f, f"{name}: injury report {lab} over context (2020+ train)", base + ctx, base + ctx + inj, 2020, binary)
        compare(f, f"{name}: injury 60m over Elo+b2b (INT spec)", base + ["hb2b", "ab2b"],
                base + ["hb2b", "ab2b", "d_min_60m", "d_pts_60m"], 2020, binary)
    # placebo: shuffle the injury feature within season
    rng = np.random.default_rng(1)
    f2 = f.copy()
    for c in ("d_min_60m", "d_pts_60m"):
        f2[c] = f2.groupby("season")[c].transform(lambda s: rng.permutation(s.to_numpy()))
    compare(f2, "placebo: shuffled injury feature", base + ctx, base + ctx + ["d_min_60m", "d_pts_60m"], 2020, True)


if __name__ == "__main__":
    main()
