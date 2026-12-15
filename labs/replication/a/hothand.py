"""REP-E06 (LIT-033 Miller & Sanjurjo): streak-selection bias, the GVT reanalysis, and NBA free throws."""
import itertools
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import ttest_1samp
from apex import RAW, SEED, experiment
from labs.replication.a.common import *
from labs.replication.a.sched import RES, logit_irls

# Input data transcribed from Table 2 of the paper (GVT's controlled shooting): shots, hit rate,
# P(hit|3 hits), count, P(hit|3 misses), count. Rows: 14 men then 12 women.
GVT = """100 .54 .50 12 .44 9;100 .35 .00 3 .43 28;100 .60 .60 25 .67 6;90 .40 .33 3 .47 15;100 .42 .33 6 .75 12;100 .57 .65 23 .25 12;
75 .56 .65 17 .29 7;50 .50 .57 7 .50 6;100 .54 .83 30 .35 20;100 .60 .57 21 .57 7;100 .58 .62 21 .57 7;100 .44 .43 7 .41 17;
100 .61 .50 18 .40 5;100 .59 .60 20 .50 6;100 .48 .33 9 .67 9;100 .34 .40 5 .43 28;100 .39 .50 8 .36 25;100 .32 .33 3 .27 30;
100 .36 .20 5 .22 27;100 .46 .29 7 .54 11;100 .41 .62 13 .32 25;100 .53 .73 15 .67 9;100 .45 .50 8 .46 13;100 .46 .71 14 .32 19;
100 .53 .39 13 .50 10;100 .25 nan 0 .32 37"""
PAPER_ADJ = {"raw_mean_diff": 0.03, "bias_adjusted_mean_diff": 0.13, "se": 0.047}


def diffs(x, k):
    """x: (reps, n) 0/1. Returns P(hit|k hits) - P(hit|k misses) per row (nan if undefined) and both parts."""
    c = np.concatenate([np.zeros((len(x), 1), np.int32), x.cumsum(1, dtype=np.int32)], axis=1)
    s = (c[:, k:-1] - c[:, :-k - 1])            # hits in the k shots before shot t
    nxt = x[:, k:]
    h, m = s == k, s == 0
    with np.errstate(invalid="ignore"):
        ph = (nxt * h).sum(1) / h.sum(1)
        pm = (nxt * m).sum(1) / m.sum(1)
    return ph - pm, ph, pm


def bias_table():
    exact = []
    for n, k in ((3, 1), (100, 3)):
        if n == 3:
            x = np.array(list(itertools.product([0, 1], repeat=3)), np.int8)
            _, ph, _ = diffs(x, 1)
            exact.append({"n": 3, "k": 1, "p": .5, "E_prop": float(np.nanmean(ph)), "paper": 5 / 12})
    rng = np.random.default_rng(SEED)
    for n, p, k, paper in ((100, .5, 5, .35), (100, .25, 3, .16), (100, .5, 3, None), (40, .5, 3, None)):
        x = (rng.random((400000, n)) < p).astype(np.int8)
        d, ph, _ = diffs(x, k)
        exact.append({"n": n, "k": k, "p": p, "E_prop": float(np.nanmean(ph)), "paper": paper, "E_diff": float(np.nanmean(d))})
    return exact


def gvt_reanalysis():
    rows = [[float(v) for v in r.split()] for r in GVT.replace("\n", "").split(";")]
    rng = np.random.default_rng(SEED)
    raw, adj, var = [], [], []
    for n, p, ph, nh, pm, nm in rows:
        if not np.isfinite(ph):
            continue
        d, a, b = diffs((rng.random((200000, int(n))) < p).astype(np.int8), 3)
        ok = np.isfinite(d)
        raw.append(ph - pm)
        adj.append(ph - pm - d[ok].mean())
        var.append(p * (1 - p) * (1 / nh + 1 / nm))
    raw, adj = np.array(raw), np.array(adj)
    return {"players": len(raw), "raw_mean_diff": float(raw.mean()), "bias_adjusted_mean_diff": float(adj.mean()),
            "se": float(np.sqrt(np.sum(var)) / len(var)), "paired_t_p_raw": float(ttest_1samp(raw, 0).pvalue),
            "n_positive_adj": int((adj > 0).sum()), "paper": PAPER_ADJ}


def free_throws():
    out = []
    for y in range(2011, 2027):
        d = pd.read_parquet(RAW / "nba" / "espn_nba_pbp" / f"play_by_play_{y}.parquet",
                            columns=["game_id", "game_play_number", "type_text", "scoring_play", "athlete_id_1",
                                     "season_type", "game_date"])
        d = d[d.type_text.str.startswith("Free Throw", na=False) & d.athlete_id_1.notna() & d.season_type.isin([2, 3])].copy()
        d["season"] = y
        out.append(d)
    f = pd.concat(out, ignore_index=True)
    f["day"] = pd.to_datetime(f.game_date.astype(str))
    f["pos"] = f.type_text.str.extract(r"(\d of \d)")[0].fillna("single")
    f.loc[f.type_text.str.contains("Technical"), "pos"] = "tech"
    f["y"] = f.scoring_play.astype(int)
    f = f.drop_duplicates(["game_id", "game_play_number"])
    return f.sort_values(["athlete_id_1", "day", "game_id", "game_play_number"], kind="stable").reset_index(drop=True)


def streak_analysis(f, seasons, k, reps=2000, min_n=100, stratify=False):
    rng = np.random.default_rng(SEED + k)
    obs, null_mean, null_var, ns = [], [], [], []
    d = f[f.season.isin(seasons)]
    for _, g in d.groupby(["athlete_id_1", "season"], sort=True):
        if len(g) < min_n:
            continue
        x = g.y.to_numpy(np.int8)
        o = diffs(x[None, :], k)[0][0]
        if not np.isfinite(o):
            continue
        if stratify:                     # shuffle only among attempts with the same position in the trip
            sim = np.tile(x, (reps, 1))
            pos = g.pos.to_numpy()
            for v in np.unique(pos):
                idx = np.flatnonzero(pos == v)
                sim[:, idx] = rng.permuted(sim[:, idx], axis=1)
        else:
            sim = rng.permuted(np.tile(x, (reps, 1)), axis=1)
        s = diffs(sim, k)[0]
        s = s[np.isfinite(s)]
        obs.append(o)
        null_mean.append(s.mean())
        null_var.append(s.var())
        ns.append(len(x))
    obs, nm, nv = np.array(obs), np.array(null_mean), np.array(null_var)
    w = 1 / nv
    adj = obs - nm
    z = adj.mean() / (np.sqrt(nv.sum()) / len(nv))
    return {"player_seasons": len(obs), "attempts": int(np.sum(ns)), "raw_mean_diff": float(obs.mean()),
            "mean_bias": float(nm.mean()), "adjusted_mean_diff": float(adj.mean()), "z_equal_weight": float(z),
            "adjusted_precision_weighted": float((w * adj).sum() / w.sum()), "z_precision_weighted": float((w * adj).sum() / np.sqrt(w.sum()))}


def add_history(f):
    """Pre-attempt features from earlier dates (ability) and earlier attempts of the same season (streak)."""
    g = f.groupby(["athlete_id_1", "season"], sort=False)
    day = f.groupby(["athlete_id_1", "day"], sort=False)
    # season and career totals strictly before the current date
    for name, grp in (("s", g), ("c", f.groupby("athlete_id_1", sort=False))):
        made = grp.y.cumsum() - f.y
        att = grp.cumcount()
        f[f"{name}_made"] = made - (day.y.cumsum() - f.y)
        f[f"{name}_att"] = att - day.cumcount()
    f["prev1"] = g.y.shift(1)
    last3 = sum(g.y.shift(i) for i in (1, 2, 3))
    f["hit1"], f["miss1"] = (f.prev1 == 1).astype(float), (f.prev1 == 0).astype(float)
    f["hit3"], f["miss3"] = (last3 == 3).astype(float), (last3 == 0).astype(float)
    return f


def forecast(f):
    lg = f.groupby("season").y.mean()
    prior = f.season.map(lg.shift(1)).fillna(lg.iloc[0])
    VAL, TEST = range(2019, 2023), range(2023, 2027)
    ll = lambda y, p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    best = None
    for m in (5, 10, 20, 40, 80):
        for wc in (0.0, 0.25, 0.5, 1.0):
            p = (wc * (f.c_made - f.s_made) + f.s_made + m * prior) / (wc * (f.c_att - f.s_att) + f.s_att + m)
            v = ll(f.y, p)[f.season.isin(VAL)].mean()
            if best is None or v < best[0]:
                best = (v, m, wc, p)
    _, m, wc, p = best
    pos = pd.get_dummies(f.pos).astype(float)
    pos = pos.loc[:, [c for c in pos.columns if c != "1 of 2"]]
    X0 = np.column_stack([np.ones(len(f)), logit(np.clip(p, .02, .98)), pos.to_numpy()])
    X1 = np.column_stack([X0, f[["hit1", "miss1", "hit3", "miss3"]].to_numpy()])
    pred = {"base": np.full(len(f), np.nan), "streak": np.full(len(f), np.nan)}
    coefs = {}
    for s in list(VAL) + list(TEST):
        tr = ((f.season < s) & (f.season >= 2013)).to_numpy()
        te = (f.season == s).to_numpy()
        for name, X in (("base", X0), ("streak", X1)):
            b, se = logit_irls(X[tr], f.y.to_numpy(float)[tr])
            pred[name][te] = expit(X[te] @ b)
        coefs[s] = {n: [float(b[i]), float(se[i])] for n, i in zip(("hit1", "miss1", "hit3", "miss3"), (-4, -3, -2, -1))}
    keep = f.season.isin(list(VAL) + list(TEST)).to_numpy()
    d = f[keep]
    out = pd.DataFrame({"event_id": d.game_id.astype(str) + ":" + d.game_play_number.astype(str), "event_time": d.day,
                        "season": d.season, "split": np.where(d.season.isin(list(VAL)), "val", "test"), "y": d.y,
                        "p__base": pred["base"][keep], "p__streak": pred["streak"][keep],
                        "group__player": d.athlete_id_1.astype(int).astype(str)})
    res = {"shrink_m": m, "career_weight": wc, "coefs_final": coefs[2026]}
    for sp in ("val", "test"):
        q = out[out.split == sp]
        res[sp] = {"n": len(q), "ll_base": float(ll(q.y, q.p__base).mean()), "ll_streak": float(ll(q.y, q.p__streak).mean()),
                   "diff_ci_by_player": boot_diff(ll(q.y, q.p__streak), ll(q.y, q.p__base), q.group__player)}
    return out, res


def main():
    res = {"bias": bias_table(), "gvt": gvt_reanalysis()}
    f = add_history(free_throws())
    res["ft_rows"] = len(f)
    res["ft_streaks"] = {}
    for label, seasons in (("2011-2018", range(2011, 2019)), ("2019-2026", range(2019, 2027))):
        for k in (1, 2, 3):
            res["ft_streaks"][f"{label} k={k}"] = streak_analysis(f, seasons, k)
            res["ft_streaks"][f"{label} k={k} trip-position strata"] = streak_analysis(f, seasons, k, stratify=True)
        print("streaks done", label, flush=True)
    pred, res["E06"] = forecast(f)
    d_, ci = res["E06"]["test"]["diff_ci_by_player"]
    status = "Preliminary" if (d_ <= -0.001 and ci[1] < 0) else ("Inconclusive" if ci[0] < 0 else "Rejected")
    experiment.save(base_meta(
        "REP-E06", "Free-throw streak state as a forecast increment over shrunk ability", ["REP-H06"], "binary",
        ["sportsdataverse-data espn_nba_pbp (CC-BY-4.0)"], pred, "base", "streak",
        {"base": {"description": "shrunk FT ability (earlier dates) + trip position", "params": [res["E06"]["shrink_m"], res["E06"]["career_weight"]], "complexity": 8},
         "streak": {"description": "base + previous 1 and 3 outcomes", "params": "logistic on prior seasons", "complexity": 12}},
        status, f"Test log loss change {d_:+.5f} (player-block 95% CI {ci[0]:+.5f} to {ci[1]:+.5f}); pre-registered minimum -0.001. "
        "A detectable but tiny dependence also reflects within-day form that a date-lagged ability estimate cannot see.",
        ["Events are individual attempts: streak features use earlier attempts of the same game, so this is in-play, not pre-game.",
         "Test seasons were already seen by Phase I labs.", "Game free throws, not the controlled shooting the paper studies."],
        "Treat as in-play only.", "hothand"), pred)
    (RES / "hothand.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
