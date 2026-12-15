"""LIT-067 (Kovalchik 2016) and LIT-069 (Angelini et al. 2022 weighted Elo).
run: uv run python -m labs.replication.b.tennis
"""
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm as gauss
from scipy.special import expit, ndtr
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm

from labs.tennis import markov
from labs.tennis.common import load, parse_score
from labs.replication.b.common import boot_diff, dump, ll, save

SRC = ["stats.tennismylife.org ATP match files (data/raw/tennis/tmlweb), non-commercial research use"]


def matches():
    d = load("atp")
    ps = [parse_score(s, b) for s, b in zip(d.score, d.best_of)]
    d["completed"] = [p[2] for p in ps]
    d["gw"] = [p[4] for p in ps]
    d["gl"] = [p[5] for p in ps]
    d["sets_w"] = [sum(1 for t in str(s).split() if _setwin(t)) for s in d.score]
    d["sets_l"] = [p[1] for p in ps]
    d["sets_l"] = d["sets_l"] - d["sets_w"]
    for c in ["winner_rank", "loser_rank"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def _setwin(tok):
    core = tok.strip("[]").split("(")[0].split("-")
    try:
        return int(core[0]) > int(core[1])
    except (ValueError, IndexError):
        return False


# ------------------------------------------------------------------ Elo
def elo(d, start, wfun=None, k_mult=1.0, gs=True):
    """Pre-match P(winner beats loser). wfun: per-match multiplier on the update."""
    r, n = defaultdict(lambda: 1500.0), defaultdict(int)
    out = np.full(len(d), np.nan)
    w_arr = np.ones(len(d)) if wfun is None else wfun
    for i, (w, l, lvl, date) in enumerate(zip(d.w, d.l, d.tourney_level, d.date)):
        if date < start:
            continue
        p = 1 / (1 + 10 ** ((r[l] - r[w]) / 400))
        out[i] = p
        g = k_mult * (1.1 if (gs and lvl == "G") else 1.0) * w_arr[i]
        kw = 250 / (max(n[w], 1) + 5) ** 0.4
        kl = 250 / (max(n[l], 1) + 5) ** 0.4
        r[w] += kw * g * (1 - p)
        r[l] -= kl * g * (1 - p)
        n[w] += 1
        n[l] += 1
    return out


# ------------------------------------------------------------------ LIT-067
def kovalchik(d):
    main = d[d.tourney_level != "D"].reset_index(drop=True)
    years = [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]

    pe2 = elo(main, pd.Timestamp("2000-01-01"))
    main["elo538_career"] = pe2
    main["elo538_1y"] = np.nan
    for y in years:
        p = elo(main, pd.Timestamp(f"{y-1}-01-01") - pd.Timedelta(days=7))
        m = main.season == y
        main.loc[m, "elo538_1y"] = p[m.to_numpy()]

    # former top-10 flag known before each tournament
    best = defaultdict(lambda: 9999)
    ft_w, ft_l = np.zeros(len(main)), np.zeros(len(main))
    for i, (w, l, rw, rl) in enumerate(zip(main.w, main.l, main.winner_rank, main.loser_rank)):
        ft_w[i], ft_l[i] = best[w] <= 10, best[l] <= 10
        best[w] = min(best[w], rw if rw == rw else 9999)
        best[l] = min(best[l], rl if rl == rl else 9999)
    main["ft_w"], main["ft_l"] = ft_w, ft_l

    rw, rl = main.winner_rank.fillna(1500), main.loser_rank.fillna(1500)
    hi_w = (rw < rl) | ((rw == rl) & (main.w < main.l))
    main["y_hi"] = hi_w.astype(int)
    main["hi"] = np.where(hi_w, main.w, main.l)
    main["lo"] = np.where(hi_w, main.l, main.w)
    main["rank_hi"] = np.where(hi_w, rw, rl)
    main["rank_lo"] = np.where(hi_w, rl, rw)
    for base, cw, cl in [("age", "winner_age", "loser_age"), ("ht", "winner_ht", "loser_ht")]:
        a, b = pd.to_numeric(main[cw], errors="coerce"), pd.to_numeric(main[cl], errors="coerce")
        main[base + "_d"] = (np.where(hi_w, a, b) - np.where(hi_w, b, a))
    main["ft_hi"] = np.where(hi_w, ft_w, ft_l)
    main["ft_lo"] = np.where(hi_w, ft_l, ft_w)
    hand_w, hand_l = main.winner_hand.eq("L"), main.loser_hand.eq("L")
    main["left_hi"] = np.where(hi_w, hand_w, hand_l).astype(float)
    main["left_lo"] = np.where(hi_w, hand_l, hand_w).astype(float)
    main["gs"] = (main.tourney_level == "G").astype(float)
    main["rounds_left"] = 8 - main.rorder
    main["logratio"] = np.log(main.rank_lo / main.rank_hi)
    main["rank_d"] = main.rank_hi - main.rank_lo
    probit_cols = ["rank_d", "ft_hi", "ft_lo", "age_d", "ht_d", "left_hi", "left_lo", "gs", "rounds_left"]
    main[probit_cols] = main[probit_cols].fillna(0)

    # per-match serve totals for the point models
    for c in ["w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon"]:
        main[c] = pd.to_numeric(main[c], errors="coerce")
    ok = (main.w_svpt > 0) & (main.l_svpt > 0)
    sv = pd.concat([
        pd.DataFrame({"date": main.date, "p": main.w, "name": main.tourney_name, "season": main.season,
                      "swon": main.w_1stWon + main.w_2ndWon, "spt": main.w_svpt,
                      "rwon": main.l_svpt - main.l_1stWon - main.l_2ndWon, "rpt": main.l_svpt})[ok],
        pd.DataFrame({"date": main.date, "p": main.l, "name": main.tourney_name, "season": main.season,
                      "swon": main.l_1stWon + main.l_2ndWon, "spt": main.l_svpt,
                      "rwon": main.w_svpt - main.w_1stWon - main.w_2ndWon, "rpt": main.w_svpt})[ok]])
    tname = sv.groupby(["name", "season"])[["swon", "spt"]].sum()

    valid = main[main.season.isin(years) & main.completed].copy()
    cols = ["logistic", "probit_plus", "basic_iid", "opp_adj", "bt1", "bt2"]
    for c in cols:
        valid[c] = np.nan
    for date, block in valid.groupby("date"):
        past = main[(main.date < date) & (main.date >= date - pd.Timedelta(weeks=52))]
        train = past[past.completed]
        X = train.logratio.to_numpy()[:, None]
        m = LogisticRegression(C=np.inf, fit_intercept=False).fit(X, train.y_hi)
        valid.loc[block.index, "logistic"] = m.predict_proba(block.logratio.to_numpy()[:, None])[:, 1]
        pm = sm.Probit(train.y_hi.to_numpy(), train[probit_cols].to_numpy(float)).fit(disp=0)
        valid.loc[block.index, "probit_plus"] = pm.predict(block[probit_cols].to_numpy(float))

        s = sv[(sv.date < date) & (sv.date >= date - pd.Timedelta(weeks=52))]
        ag = s.groupby("p")[["swon", "spt", "rwon", "rpt"]].sum()
        f, g = ag.swon / ag.spt, ag.rwon / ag.rpt
        f_av, g_av = ag.swon.sum() / ag.spt.sum(), ag.rwon.sum() / ag.rpt.sum()
        grp = past.assign(dummy=0)
        ranks = pd.concat([grp[["w", "winner_rank"]].set_axis(["p", "r"], axis=1),
                           grp[["l", "loser_rank"]].set_axis(["p", "r"], axis=1)]).groupby("p").r.last()
        top = ranks.reindex(f.index).fillna(1500) < 100
        imp = {k: (f[top == k].mean(), g[top == k].mean()) for k in (True, False)}

        def stat(p, rank):
            return (f[p], g[p]) if p in f.index else imp[bool(rank < 100)]

        for i, row in block.iterrows():
            fa, ga = stat(row.hi, row.rank_hi)
            fb, gb = stat(row.lo, row.rank_lo)
            key = (row.tourney_name, row.season - 1)
            ft = tname.swon[key] / tname.spt[key] if key in tname.index else f_av
            for col, pa, pb in [("basic_iid", fa, fb),
                                ("opp_adj", ft + (fa - f_av) - (gb - g_av), ft + (fb - f_av) - (ga - g_av))]:
                pa, pb = (round(float(np.clip(x, .3, .9)), 3) for x in (pa, pb))
                valid.at[i, col] = markov.match_dist(pa, pb, int(row.best_of))[0]

        for col, weeks in [("bt1", 52), ("bt2", 104)]:
            win = main[(main.date < date) & (main.date >= date - pd.Timedelta(weeks=weeks))]
            for surf, sb in block.groupby("surface"):
                h = win[win.surface == surf]
                players = pd.Index(pd.unique(pd.concat([h.w, h.l])))
                pred = pd.Series(np.nan, index=sb.index)
                if len(h) > 30:
                    n = len(h)
                    a, b = players.get_indexer(h.w), players.get_indexer(h.l)
                    X = np.zeros((2 * n, len(players)))
                    r = np.arange(n)
                    X[r, a] = X[n + r, a] = 1
                    X[r, b] = X[n + r, b] = -1
                    age = np.where(h.date < date - pd.Timedelta(weeks=52), .5, 1.0)
                    wt = np.r_[h.gw * age, h.gl * age]
                    yy = np.r_[np.ones(n), np.zeros(n)]
                    fit = LogisticRegression(C=10, fit_intercept=False, max_iter=2000).fit(X, yy, sample_weight=wt)
                    ab = pd.Series(fit.coef_[0], index=players)
                    ai, bi = ab.reindex(sb.hi).to_numpy(), ab.reindex(sb.lo).to_numpy()
                    # Bradley-Terry on games gives P(win a game); this is the paper's match probability
                    pred = pd.Series(expit(ai - bi), index=sb.index)
                valid.loc[sb.index, col] = pred
    for c in ["bt1", "bt2"]:
        valid[c] = valid[c].fillna(0.5)

    # Elo probabilities are computed as P(winner beats loser): re-orient to P(higher-ranked wins)
    for c in ["elo538_1y", "elo538_career"]:
        valid[c] = np.where(valid.y_hi == 1, valid[c], 1 - valid[c])
    names = ["logistic", "probit_plus", "basic_iid", "opp_adj", "bt1", "bt2", "elo538_1y", "elo538_career"]
    table = {}
    for label, f in [("2014", valid[valid.season == 2014]),
                     ("2015-2019", valid[valid.season.between(2015, 2019)]),
                     ("2021-2026", valid[valid.season >= 2021])]:
        t = {"n": len(f), "higher_rank_win_rate": f.y_hi.mean()}
        for c in names:
            p, y = f[c].to_numpy(float), f.y_hi.to_numpy()
            top = f.rank_hi <= 30
            hit = (p > .5) == (y == 1)
            t[c] = {"accuracy": hit.mean(), "calibration_ratio": p.sum() / y.sum(), "log_loss": ll(y, p).mean(),
                    "discrimination": p[y == 1].mean() - p[y == 0].mean(),
                    "acc_top30": hit[top.to_numpy()].mean(), "acc_lower": hit[~top.to_numpy()].mean()}
        wk = f.date.astype(str)
        t["elo_career_minus_logistic_ll"] = boot_diff(ll(f.y_hi, f.elo538_career), ll(f.y_hi, f.logistic), wk)
        t["elo_1y_minus_logistic_ll"] = boot_diff(ll(f.y_hi, f.elo538_1y), ll(f.y_hi, f.logistic), wk)
        table[label] = t
    dump("kovalchik", table)

    flip = valid.hi > valid.lo
    preds = pd.DataFrame({"event_id": [f"{r.tourney_id}-{r.w}-{r.l}-{r.round}" for r in valid.itertuples()],
                          "event_time": valid.date, "season": valid.season,
                          "split": np.where(valid.season == 2014, "val", "test"),
                          "y": np.where(flip, 1 - valid.y_hi, valid.y_hi)})
    for c in names:
        preds["p__" + c] = np.where(flip, 1 - valid[c], valid[c])
    preds = preds.drop_duplicates("event_id")
    save("REP-E23", preds, sport="tennis", task="binary", module="tennis",
         title="Replication of Kovalchik (2016): tennis forecasting model comparison, 2014 and 2015-2026",
         models={"logistic": ("Klaassen-Magnus rank-ratio logit, 52-week refit", {}, 1),
                 "probit_plus": ("Del Corral & Prieto-Rodriguez style probit", {}, 3),
                 "basic_iid": ("IID points from 52-week serve averages", {}, 2),
                 "opp_adj": ("Barnett-Clarke opponent-adjusted IID", {}, 3),
                 "bt1": ("surface Bradley-Terry on games, 52 weeks", {"C": 10}, 3),
                 "bt2": ("same, 104 weeks, older half weight", {"C": 10}, 3),
                 "elo538_1y": ("FiveThirtyEight Elo from previous season", {"K": "250/(m+5)^0.4"}, 1),
                 "elo538_career": ("FiveThirtyEight Elo from 2000", {"K": "250/(m+5)^0.4"}, 1)},
         baseline="logistic", primary="elo538_career", sources=SRC,
         train=(int(len(main)), "rolling 52-104 weeks before each tournament; Elo from 2000"),
         status="Rejected",
         interpretation="2014 results reproduce closely. Career Elo beats the rank logit in 2014 but the advantage does "
                        "not meet the 0.005 log-loss threshold in 2015-2019 or 2021-2026. See research/replications/LIT-067.md.",
         weaknesses="Out-of-period seasons were already seen by APEX tennis work. No bookmaker benchmark (tennis-data "
                    "403). Prize, seed-only and low-level/common-opponent models omitted. Bradley-Terry uses a ridge "
                    "penalty the paper does not.")


# ------------------------------------------------------------------ LIT-069
def welo(d):
    m = d[(d.tourney_level != "D") & (d.date >= "2005-07-04") & d.completed
          & (d.winner_rank <= 500) & (d.loser_rank <= 500)].copy()
    while True:  # package rule: keep players with >= 10 matches (uses the whole sample, as published)
        c = pd.concat([m.w, m.l]).value_counts()
        keep = m.w.isin(c[c >= 10].index) & m.l.isin(c[c >= 10].index)
        if keep.all():
            break
        m = m[keep]
    m = m.reset_index(drop=True)
    start = pd.Timestamp("2005-01-01")
    games = (m.gw / (m.gw + m.gl)).to_numpy()
    sets = (m.sets_w / (m.sets_w + m.sets_l)).to_numpy()
    burn = (m.season <= 2011).to_numpy()
    m["elo"] = elo(m, start, gs=False)
    m["welo_games"] = elo(m, start, wfun=games, gs=False)
    m["welo_sets"] = elo(m, start, wfun=sets, gs=False)
    # control: same average step size as WElo but no scoreline information
    mean_f = float(games[burn].mean())
    m["elo_smallk"] = elo(m, start, k_mult=mean_f, gs=False)
    grid = [.4, .5, .6, .7, .8, .9, 1.0, 1.15]
    cache = {k: elo(m, start, k_mult=k, gs=False) for k in grid}
    best_k = min(grid, key=lambda k: -np.log(cache[k][burn]).mean())
    m["elo_tunedk"] = cache[best_k]
    cacheg = {k: elo(m, start, wfun=games, k_mult=k / mean_f, gs=False) for k in grid}
    best_kg = min(grid, key=lambda k: -np.log(cacheg[k][burn]).mean())
    m["welo_tunedk"] = cacheg[best_kg]

    names = ["elo", "welo_games", "welo_sets", "elo_smallk", "elo_tunedk", "welo_tunedk"]
    hi_w = (m.winner_rank < m.loser_rank) | ((m.winner_rank == m.loser_rank) & (m.w < m.l))
    m["y_i"] = hi_w.astype(int)
    for c in names:
        m["pi_" + c] = np.where(hi_w, m[c], 1 - m[c])
    res = {"n_clean": len(m), "mean_games_weight": mean_f, "tuned_k_mult_elo": best_k,
           "tuned_effective_k_mult_welo": best_kg}
    periods = [("2012-2020", m.season.between(2012, 2020)), ("2021-2026", m.season >= 2021)]
    periods += [(str(y), m.season == y) for y in range(2012, 2027)]
    for label, mask in periods:
        f = m[mask]
        t = {"n": len(f), "better_ranked_win_rate": f.y_i.mean()}
        for c in names:
            p, y = f["pi_" + c].to_numpy(), f.y_i.to_numpy()
            q = {}
            for quant in (0.0, 0.5):
                sel = p > np.quantile(p, quant)
                q[f"package_ACC_q{quant}"] = y[sel].mean()
            t[c] = {"accuracy": ((p > .5) == (y == 1)).mean(), "log_loss": ll(y, p).mean(),
                    "brier": ((p - y) ** 2).mean(), **q}
        wk = f.date.astype(str)
        base = ll(f.y_i, f.pi_elo)
        for c in names[1:]:
            t[f"{c}_minus_elo_ll"] = boot_diff(ll(f.y_i, f["pi_" + c]), base, wk)
        t["welo_tuned_minus_elo_tuned_ll"] = boot_diff(ll(f.y_i, f.pi_welo_tunedk), ll(f.y_i, f.pi_elo_tunedk), wk)
        res[label] = t
    dump("welo", res)

    f = m[m.season >= 2012]
    flip = f.w > f.l  # alphabetical orientation
    preds = pd.DataFrame({"event_id": [f"{r.tourney_id}-{r.w}-{r.l}-{r.round}" for r in f.itertuples()],
                          "event_time": f.date, "season": f.season,
                          "split": np.where(f.season <= 2020, "val", "test"), "y": np.where(flip, 0, 1)})
    for c in names:
        preds["p__" + c] = np.where(flip, 1 - f[c], f[c])
    preds = preds.drop_duplicates("event_id")
    save("REP-E24", preds, sport="tennis", task="binary", module="tennis",
         title="Replication of Angelini et al. (2022): games-weighted Elo vs Elo",
         models={"elo": ("Elo with K=250/(N+5)^0.4", {}, 1), "welo_games": ("update times games share", {}, 1),
                 "welo_sets": ("update times sets share", {}, 1),
                 "elo_smallk": ("Elo with K scaled by mean games share", {"mult": mean_f}, 1),
                 "elo_tunedk": ("Elo with K multiplier tuned 2005-2011", {"mult": best_k}, 1),
                 "welo_tunedk": ("WElo with K multiplier tuned 2005-2011", {"effective": best_kg}, 1)},
         baseline="elo", primary="welo_games", sources=SRC, train=(int(burn.sum()), "2005-07 to 2011"),
         status="Preliminary",
         interpretation="Games-weighted Elo beats Elo at K=250/(N+5)^0.4, but plain Elo with a smaller K gains as much; "
                        "no detectable scoreline information. See research/replications/LIT-069.md.",
         weaknesses="Source is TML not tennis-data.co.uk (403); player i for accuracy is the better-ranked player, not "
                    "the B365 favourite; >=10 match filter uses the whole sample as the published package does.",
         ablations=[{"removed": "scoreline weighting (same mean step)", "model": "elo_smallk",
                     "note": "isolates scoreline information from a smaller K"}])


if __name__ == "__main__":
    d = matches()
    kovalchik(d)
    welo(d)
