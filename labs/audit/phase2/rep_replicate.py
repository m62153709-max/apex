"""Independent checks of REP-E01, E05, E20, E24 from raw files, without the replication lab's code.
uv run python -m labs.audit.phase2.rep_replicate
"""
import json
import re
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

from apex import RAW, ROOT
from labs.audit import nba as A
from labs.audit.stats import cluster_test, crps, logloss


def rest_nba():
    """REP-E01: margin model with and without rest, on the auditor's own Elo features."""
    g = A.games()
    g = g[g.season_type == 2].reset_index(drop=True)
    elo, last, season, rows = defaultdict(lambda: 1500.0), {}, None, []
    for day, block in g.groupby("day", sort=True):
        if block.season.iloc[0] != season:
            season = block.season.iloc[0]
            elo = defaultdict(lambda: 1500.0, {t: 1500 + .75 * (r - 1500) for t, r in elo.items()})
            last = {}
        d = pd.Timestamp(day)
        for x in block.itertuples():
            rest = {}
            for s, t in (("h", x.home_id), ("a", x.away_id)):
                rest[s] = min((d - last[t]).days - 1, 3) if t in last else 3
            rows.append({"game_id": x.game_id, "elo": (elo[x.home_id] - elo[x.away_id]) / 100,
                         "hfa": 0.0 if x.neutral else 1.0,
                         **{f"r{k}": float(rest["h"] == k) - float(rest["a"] == k) for k in (0, 1, 2)}})
        for x in block.itertuples():
            diff = elo[x.home_id] - elo[x.away_id] + (0 if x.neutral else 70)
            y = float(x.home_score > x.away_score)
            m = abs(x.home_score - x.away_score)
            step = 20 * (m + 3) ** .8 / max(7.5 + .006 * (diff if y else -diff), 1.0) * (y - 1 / (1 + 10 ** (-diff / 400)))
            elo[x.home_id] += step
            elo[x.away_id] -= step
            last[x.home_id] = last[x.away_id] = d
    f = g.merge(pd.DataFrame(rows), on="game_id")
    f["margin"] = f.home_score - f.away_score
    test = [2023, 2024, 2025, 2026]
    pb, sb = A.walk(f, ["elo", "hfa"], "margin", test, 2008, False)
    pr, sr = A.walk(f, ["elo", "hfa", "r0", "r1", "r2"], "margin", test, 2008, False)
    t = f.season.isin(test).to_numpy()
    y = f.margin.to_numpy(float)[t]
    day = f.day.to_numpy()[t]
    return {"mse": cluster_test((y - pr[t]) ** 2 - (y - pb[t]) ** 2, day),
            "crps": cluster_test(crps(y, pr[t], sr[t]) - crps(y, pb[t], sb[t]), day), "n": int(t.sum())}


def market_nfl():
    """REP-E05: de-vigged closing moneyline vs prior-season home win rate."""
    d = pd.read_csv(RAW / "nfl" / "intelligence" / "games.csv")
    d = d[(d.game_type == "REG") & d.result.notna() & (d.result != 0)].copy()
    d["y"] = (d.result > 0).astype(float)
    dec = lambda o: np.where(o > 0, 1 + o / 100, 1 + 100 / -o)
    h, a = 1 / dec(d.home_moneyline), 1 / dec(d.away_moneyline)
    d["p"] = h / (h + a)
    rate = {s: d[d.season < s].y.mean() for s in range(2016, 2026)}
    t = d[d.season.between(2016, 2025) & d.p.notna()]
    diff = logloss(t.y.to_numpy(), t.p.to_numpy()) - logloss(t.y.to_numpy(), t.season.map(rate).to_numpy())
    return {"market_minus_homerate": cluster_test(diff, t.gameday.to_numpy()), "n": len(t),
            "market_log_loss": float(logloss(t.y.to_numpy(), t.p.to_numpy()).mean())}


def batting():
    """REP-E20: James-Stein shrinkage of arcsine-transformed first-half averages."""
    rows = []
    for y in [*range(2015, 2020), *range(2021, 2026)]:
        z = zipfile.ZipFile(RAW / "mlb" / "retrosheet" / f"{y}csvs.zip")
        b = pd.read_csv(z.open(f"{y}batting.csv"), usecols=["id", "date", "stattype", "gametype", "b_ab", "b_h"],
                        low_memory=False)
        b = b[(b.stattype == "value") & (b.gametype == "regular")]
        first = (b.date // 100 % 100) <= 6
        g1, g2 = (b[m].groupby("id")[["b_ab", "b_h"]].sum() for m in (first, ~first))
        d = g1.join(g2, lsuffix="1", rsuffix="2", how="inner")
        d = d[(d.b_ab1 >= 11) & (d.b_ab2 >= 11)]
        fit = g1[g1.b_ab >= 11]
        x = np.arcsin(np.sqrt((fit.b_h + .25) / (fit.b_ab + .5)))
        v = 1 / (4 * fit.b_ab)
        mu = np.sum(x / v) / np.sum(1 / v)
        k = len(x)
        shrink = max(0.0, 1 - (k - 3) / np.sum((x - mu) ** 2 / v))
        est = mu + shrink * (x - mu)
        p = np.sin(est.loc[d.index]) ** 2
        actual = d.b_h2 / d.b_ab2
        rows.append(pd.DataFrame({"id": d.index, "season": y,
                                  "diff": (p - actual) ** 2 - (d.b_h1 / d.b_ab1 - actual) ** 2,
                                  "naive": (d.b_h1 / d.b_ab1 - actual) ** 2}))
    t = pd.concat(rows)
    return {"js_minus_naive_mse": cluster_test(t["diff"].to_numpy(), t.id.to_numpy()), "n": len(t),
            "relative": float(t["diff"].mean() / t.naive.mean())}


def welo():
    """REP-E24: games-weighted Elo vs Elo, with and without a tuned step size."""
    fs = [RAW / "tennis" / "tmlweb" / f"atp_{y}.csv" for y in range(2005, 2027)]
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs if f.exists()], ignore_index=True)
    d = d[d.score.notna() & (d.tourney_level != "D")]
    d = d[~d.score.astype(str).str.contains(r"RET|W/O|DEF|Walk|ABD", case=False, regex=True)]
    d = d[(pd.to_numeric(d.winner_rank, errors="coerce") <= 500) & (pd.to_numeric(d.loser_rank, errors="coerce") <= 500)]
    order = {"RR": 0, "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "BR": 7, "F": 8}
    d["o"] = d["round"].map(order).fillna(0)
    d = d.sort_values(["tourney_date", "o", "tourney_id", "match_num"], kind="stable").reset_index(drop=True)

    def share(s):
        sets = [tuple(map(int, m)) for m in re.findall(r"(?<![\[\d])(\d+)-(\d+)", s)]
        w, l = sum(a for a, _ in sets), sum(b for _, b in sets)
        return w / (w + l) if w + l else 1.0
    f = d.score.astype(str).map(share).to_numpy()
    season = (pd.to_datetime(d.tourney_date.astype(int).astype(str)) + pd.Timedelta(days=7)).dt.year.to_numpy()

    def run(weight, mult):
        r, n = defaultdict(lambda: 1500.0), defaultdict(int)
        p = np.empty(len(d))
        for i, (w, l) in enumerate(zip(d.winner_name, d.loser_name)):
            p[i] = 1 / (1 + 10 ** ((r[l] - r[w]) / 400))
            g = mult * weight[i] * (1 - p[i])
            kw, kl = 250 / (max(n[w], 1) + 5) ** .4, 250 / (max(n[l], 1) + 5) ** .4
            r[w] += kw * g
            r[l] -= kl * g
            n[w] += 1
            n[l] += 1
        return -np.log(p)
    one = np.ones(len(d))
    grid = [.4, .5, .6, .7, .8, .9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0]
    burn, test = season <= 2011, season >= 2021
    best = {name: min((run(wt, k) for k in grid), key=lambda x: x[burn].mean())
            for name, wt in (("elo", one), ("welo", f))}
    base, w1 = run(one, 1.0), run(f, 1.0)
    week = d.tourney_date.to_numpy()
    out = {}
    for label, mask in (("2012-2020", (season >= 2012) & (season <= 2020)), ("2021-2026", test)):
        out[label] = {"n": int(mask.sum()),
                      "welo_minus_elo_fixed_k": cluster_test((w1 - base)[mask], week[mask]),
                      "welo_minus_elo_tuned_k": cluster_test((best["welo"] - best["elo"])[mask], week[mask])}
    return out


def main():
    out = {}
    for name, fn in (("REP-E01", rest_nba), ("REP-E05", market_nfl), ("REP-E20", batting), ("REP-E24", welo)):
        out[name] = fn()
        print(name, json.dumps(out[name], default=float), flush=True)
    (ROOT / "labs" / "audit" / "phase2" / "rep_replicate.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
