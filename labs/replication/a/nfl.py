"""REP-E04 (LIT-A02 Lopez & Bliss rest), REP-E05 (LIT-052 Lopez, Matthews & Baumer: market probabilities and
a state-space model on their logits)."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from apex import RAW, experiment
from labs.replication.a.common import *
from labs.replication.a.sched import RES, logit_irls

DROPPED = """2010 16 PHI MIN;2010 17 DET MIN;2010 17 PHI DAL;2020 4 KC NE;2020 5 KC LV;2020 5 TEN BUF;2020 6 MIA NYJ;2020 6 TEN HOU;
2020 6 BUF KC;2020 6 NE DEN;2020 7 LAC JAX;2020 7 DEN KC;2020 7 NE SF;2020 7 NYJ BUF;2020 7 TEN PIT;2020 8 DEN LAC;2020 8 CIN TEN;
2020 8 MIA LA;2020 8 BAL PIT;2020 9 DAL PIT;2020 9 LAC LV;2020 9 ATL DEN;2020 9 IND BAL;2020 9 JAX HOU;2020 10 MIA LAC;2020 11 DEN MIA;
2020 11 LAC NYJ;2020 12 DEN NO;2020 12 BUF LAC;2020 12 NYJ MIA;2020 12 PIT BAL;2020 13 PIT WAS;2020 13 BAL DAL;2020 14 CLE BAL;
2020 14 BUF PIT;2020 14 SF WAS;2020 14 CIN DAL;2021 15 TB NO;2021 15 LA SEA;2021 15 JAX HOU;2021 15 PIT TEN;2021 15 PHI WAS;
2021 15 CLE LV;2021 16 PHI NYG;2021 16 LV DEN;2021 16 MIN LA;2021 16 DAL WAS;2021 16 SEA CHI;2021 16 GB CLE;2022 17 CIN BUF;
2022 18 BUF NE;2022 18 CIN BAL"""


def games():
    g = pd.read_csv(RAW / "nfl" / "games.csv")
    g = g[(g.game_type == "REG") & g.home_score.notna()].copy()
    ren = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    g["home_team"], g["away_team"] = g.home_team.replace(ren), g.away_team.replace(ren)
    g["day"] = pd.to_datetime(g.gameday)
    g["margin"] = g.home_score - g.away_score
    g["neutral"] = g.location == "Neutral"
    g["home_id"], g["away_id"] = g.home_team, g.away_team
    return g.sort_values(["day", "game_id"]).reset_index(drop=True)


def add_categories(g):
    played = {(s, t, w) for s, w, h, a in zip(g.season, g.week, g.home_team, g.away_team) for t in (h, a)}
    bye = []
    for r in g.itertuples():
        hb = r.week > 1 and (r.season, r.home_team, r.week - 1) not in played
        ab = r.week > 1 and (r.season, r.away_team, r.week - 1) not in played
        bye.append(int(hb) - int(ab))
    d = g.home_rest - g.away_rest
    hm, am = g.home_rest.between(9, 11), g.away_rest.between(9, 11)
    g["bye"] = bye
    g["mini"] = np.where((hm ^ am) & (d.abs() >= 2), np.sign(d), 0)
    g["mnf"] = np.where((d.abs() >= 1) & (np.minimum(g.home_rest, g.away_rest) <= 6), np.sign(d), 0)
    drop = {tuple(x.strip().split()) for x in DROPPED.split(";")}
    g["dropped"] = [(str(s), str(w), h, a) in drop for s, w, h, a in zip(g.season, g.week, g.home_team, g.away_team)]
    return g


def lb_model(d, ycol, split_bye, grid_half=4):
    """Exact posterior of the Lopez-Bliss Gaussian season-level state-space model (hyperparameters on a grid)."""
    seasons = sorted(d.season.unique())
    teams = sorted(set(d.home_team) | set(d.away_team))
    S, T, n = len(seasons), len(teams), len(d)
    si = d.season.map({s: i for i, s in enumerate(seasons)}).to_numpy()
    hi = d.home_team.map({t: i for i, t in enumerate(teams)}).to_numpy()
    ai = d.away_team.map({t: i for i, t in enumerate(teams)}).to_numpy()
    home = (~d.neutral).to_numpy(float)
    names = ["ha_intercept", "ha_trend", "mnf", "mini"] + (["bye_pre", "bye_post"] if split_bye else ["bye"])
    cols = [home, home * si, d.mnf.to_numpy(float), d.mini.to_numpy(float)]
    b = d.bye.to_numpy(float)
    cols += [b * (d.season <= 2010), b * (d.season >= 2011)] if split_bye else [b]
    K = len(names)
    X = np.zeros((n, S * T + K))
    X[np.arange(n), si * T + hi] += 1
    X[np.arange(n), si * T + ai] -= 1
    X[:, S * T:] = np.column_stack(cols)
    y = d[ycol].to_numpy(float)
    XtX, Xty, yty = X.T @ X, X.T @ y, y @ y
    lag = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])

    def post(h):
        st, sg, gam = h
        v = np.empty(S)                               # var theta_s = gam^2 var_{s-1} + st^2
        v[0] = st ** 2
        for s in range(1, S):
            v[s] = gam ** 2 * v[s - 1] + st ** 2
        C = v[np.minimum.outer(np.arange(S), np.arange(S))] * gam ** lag
        Ci = np.linalg.inv(C)
        prec = np.zeros((S * T + K, S * T + K))
        prec[:S * T, :S * T] = np.kron(Ci, np.eye(T))
        prec[S * T:, S * T:] = np.eye(K) / 25.0
        P = prec + XtX / sg ** 2
        L = np.linalg.cholesky(P)
        z = np.linalg.solve(L, Xty / sg ** 2)
        logdet_prior = T * np.linalg.slogdet(C)[1] + K * np.log(25.0)
        lml = -0.5 * (n * np.log(sg ** 2) + logdet_prior + 2 * np.log(np.diag(L)).sum() + yty / sg ** 2 - z @ z)
        lp = lml - 0.5 * (st ** 2 + sg ** 2) / 25.0
        Li = np.linalg.solve(L, np.eye(len(P))[:, S * T:])      # columns of L^-1 for the K effects
        mean = np.linalg.solve(L.T, z)[S * T:]
        return lp, mean, Li.T @ Li

    r = minimize(lambda h: -post(h)[0], [4.0, 13.0, 0.5], method="L-BFGS-B", bounds=[(1, 10), (1, 20), (0.05, 0.999)])
    mode = r.x
    sds = []
    for i in range(3):
        e = np.zeros(3)
        e[i] = [0.15, 0.1, 0.02][i]
        hi_, lo_ = np.clip(mode + e, [1, 1, .05], [10, 20, .999]), np.clip(mode - e, [1, 1, .05], [10, 20, .999])
        curv = -(post(hi_)[0] - 2 * post(mode)[0] + post(lo_)[0]) / e[i] ** 2
        sds.append(1 / np.sqrt(max(curv, 1e-3)))
    axes = [np.unique(np.clip(mode[i] + sds[i] * np.linspace(-3, 3, 2 * grid_half + 1), [1, 1, .05][i], [10, 20, .999][i]))
            for i in range(3)]
    res = [post((a, c, e)) for a in axes[0] for c in axes[1] for e in axes[2]]
    lp = np.array([x[0] for x in res])
    w = np.exp(lp - lp.max())
    w /= w.sum()
    rng = np.random.default_rng(1)
    pick = rng.choice(len(res), 40000, p=w)
    draws = np.empty((40000, K))
    for k in np.unique(pick):
        m = pick == k
        draws[m] = rng.multivariate_normal(res[k][1], res[k][2], m.sum())
    out = {"n": n, "hyper_mode_team_game_gamma": mode.tolist()}
    for j, nm in enumerate(names):
        x = draws[:, j]
        out[nm] = {"median": float(np.median(x)), "ci": [float(np.quantile(x, .025)), float(np.quantile(x, .975))],
                   "p_pos": float((x > 0).mean())}
    if split_bye:
        out["p_post_lt_pre"] = float((draws[:, 5] < draws[:, 4]).mean())
    return out


def replicate_bye(g):
    out = {}
    d = g[g.season.between(2002, 2023) & ~g.dropped]
    none = (d.bye == 0) & (d.mini == 0) & (d.mnf == 0)
    out["counts"] = {"n": len(d), "equivalent": int(none.sum()),
                     **{c: {"home": int((d[c] == 1).sum()), "away": int((d[c] == -1).sum())} for c in ("mnf", "mini", "bye")}}
    out["model1_margin"] = lb_model(d, "margin", False)
    out["model2_margin"] = lb_model(d, "margin", True)
    out["model3_spread"] = lb_model(d, "spread_line", False)
    out["model4_spread"] = lb_model(d, "spread_line", True)
    d = g[g.season.between(2002, 2025) & ~g.dropped]
    out["extended_2002_2025_margin"] = lb_model(d, "margin", True)
    out["extended_2002_2025_spread"] = lb_model(d, "spread_line", True)
    d = g[g.season.between(2011, 2025) & ~g.dropped]
    out["post_2011_2025_margin"] = lb_model(d, "margin", False)
    return out


def bye_experiment(g):
    r = g[~g.dropped].copy()
    r["home_court"] = (~r.neutral).astype(float)
    VAL, TEST = range(2012, 2020), range(2020, 2026)
    grid = [(t, c, l) for t in (60., 120., 240., 480., 1e6) for c in (0.1, 0.3, 0.6, 1.0) for l in (1., 3., 8., 20.)]
    full = g.copy()
    full["home_court"] = (~full.neutral).astype(float)
    params, mse = tune_decay(full, VAL, grid=grid)
    full["m0"] = decay_ridge(full, *params, range(2003, 2026))
    r = full[~full.dropped & full.season.between(2003, 2025)].reset_index(drop=True)
    for c in ("mnf", "mini", "bye"):
        r[c] = r[c].astype(float)
    score = list(VAL) + list(TEST)
    keep = r.season.isin(score).to_numpy()
    d = r[keep]
    pred = pd.DataFrame({"event_id": d.game_id, "event_time": d.day, "season": d.season,
                         "split": np.where(d.season.isin(list(VAL)), "val", "test"), "y": d.margin.astype(float)})
    for name, feats in (("decay", []), ("rest", ["mnf", "mini", "bye"]), ("bye_only", ["bye"])):
        mu, sd = second_stage(r, feats, score)
        pred[f"mu__{name}"], pred[f"sigma__{name}"] = mu[keep], sd[keep]
    pred["group__week"] = d.season.astype(str) + "_" + d.week.astype(str)
    res = {}
    for sp in ("val", "test"):
        q = pred[pred.split == sp]
        res[sp] = {"mse_decay": float(np.mean((q.y - q.mu__decay) ** 2)), "mse_rest": float(np.mean((q.y - q.mu__rest) ** 2)),
                   "diff_ci": boot_diff((q.y - q.mu__rest) ** 2, (q.y - q.mu__decay) ** 2, q.group__week)}
    d_, ci = res["test"]["diff_ci"]
    status = "Preliminary" if (d_ <= -0.3 and ci[1] < 0) else ("Inconclusive" if ci[0] < 0 else "Rejected")
    experiment.save(base_meta(
        "REP-E04", "NFL rest categories (MNF, mini-bye, bye) as a margin-forecast increment", ["REP-H04"], "continuous",
        ["nflverse games.csv (CC-BY-4.0)"], pred, "decay", "rest",
        {"decay": {"description": "walk-forward decay ridge + intercept", "params": list(params), "complexity": 33},
         "rest": {"description": "decay + MNF/mini/bye indicators", "params": "OLS prior seasons", "complexity": 36},
         "bye_only": {"description": "decay + bye indicator", "params": "OLS prior seasons", "complexity": 34}},
        status, f"Test MSE change {d_:+.3f} pts^2 (95% CI {ci[0]:+.3f} to {ci[1]:+.3f}); pre-registered minimum -0.3.",
        ["Recent NFL seasons were seen by Phase I labs.", "Baseline has no quarterback or injury information.",
         "Coefficients pool pre- and post-2011 seasons although the paper reports a break in 2011."],
        "Do not add NFL rest terms.", "nfl"), pred)
    return {"params": params, "val_mse_tuning": mse, **res}


# ---------- LIT-052 ----------
def devig(g):
    imp = lambda l: np.where(l >= 100, 100 / (100 + l), -l / (100 - l))
    ph, pa = imp(g.home_moneyline.to_numpy(float)), imp(g.away_moneyline.to_numpy(float))
    return ph / (ph + pa), ph + pa - 1


def lmb_fit(d):
    """Model IHA of Lopez et al.: logit(market p) Gaussian around theta_h - theta_a + alpha0 + alpha_home; weekly and
    seasonal AR(1) strengths. Hyperparameters by exact Kalman marginal likelihood (paper: JAGS MCMC)."""
    teams = sorted(set(d.home_team) | set(d.away_team))
    T = len(teams)
    hi = d.home_team.map({t: i for i, t in enumerate(teams)}).to_numpy()
    ai = d.away_team.map({t: i for i, t in enumerate(teams)}).to_numpy()
    z = logit(d.p.to_numpy())
    nonneutral = (~d.neutral).to_numpy()
    seas, week = d.season.to_numpy(), d.week.to_numpy()
    blocks, prev = [], None
    for s, w in sorted(set(zip(seas, week))):
        blocks.append((s, w, np.flatnonzero((seas == s) & (week == w))))

    def run(par, keep=False):
        sg, ss, sw, gs, gw, sa = par
        m = np.zeros(2 * T + 1)                       # theta, alpha0, alpha_team
        P = np.diag(np.r_[np.full(T, ss ** 2), 25.0, np.full(T, sa ** 2)])
        ll, path, pre, last = 0.0, [], {}, None
        for s, w, idx in blocks:
            if last is not None:
                g_, q = (gw, sw) if s == last else (gs, ss)
                m[:T] *= g_
                P[:T, :] *= g_
                P[:, :T] *= g_
                P[np.arange(T), np.arange(T)] += q ** 2
            last = s
            if keep:
                for i in idx:
                    pre[i] = m[hi[i]] - m[ai[i]] + nonneutral[i] * (m[T] + m[T + 1 + hi[i]])
            for i in idx:
                j = [hi[i], ai[i]] + ([T, T + 1 + hi[i]] if nonneutral[i] else [])
                c = np.array([1.0, -1.0] + ([1.0, 1.0] if nonneutral[i] else []))
                PH = P[:, j] @ c
                V = c @ PH[j] + sg ** 2
                e = z[i] - c @ m[j]
                ll += -0.5 * (np.log(2 * np.pi * V) + e * e / V)
                m = m + PH * (e / V)
                P = P - np.outer(PH, PH) / V
            if keep:
                path.append(m[:T] - m[:T].mean())
        return (ll, m, np.array(path), pre) if keep else ll

    r = minimize(lambda p: -run(p), [0.25, 0.35, 0.15, 0.7, 0.97, 0.1], method="L-BFGS-B",
                 bounds=[(.05, .6), (.05, .8), (.01, .5), (.1, 1.0), (.8, 1.1), (.005, .5)])
    ll, m, path, pre = run(r.x, keep=True)
    keys = ["sigma_game", "sigma_season", "sigma_week", "gamma_season", "gamma_week", "sigma_alpha_team"]
    return dict(zip(keys, map(float, r.x))), {"home_adv_prob": float(expit(m[T])), "strength_sd": float(path.std()),
                                              "n": int(len(d))}, pre, r.x


def market(g):
    m = g[g.home_moneyline.notna() & g.away_moneyline.notna() & (g.season >= 2006) & (g.season <= 2025)].copy()
    m["p"], m["vig"] = devig(m)
    res = {"coverage": {int(s): int(v) for s, v in m.groupby("season").size().items()}, "mean_vig": float(m.vig.mean())}
    for label, q in (("2006-2015", m.season <= 2015), ("2016-2025", m.season >= 2016)):
        d = m[q].reset_index(drop=True)
        hyper, summ, pre, _ = lmb_fit(d)
        y = (d.margin > 0).astype(float).where(d.margin != 0, 0.5).to_numpy()
        # Hosmer-Lemeshow on 10 equal-sized bins
        b = pd.qcut(d.p, 10, labels=False, duplicates="drop")
        hl = sum((y[b == k].sum() - d.p[b == k].sum()) ** 2 / (d.p[b == k] * (1 - d.p[b == k])).sum() for k in np.unique(b))
        from scipy.stats import chi2
        res[label] = {"state_space": hyper, **summ, "mean_home_p": float(d.p.mean()), "home_win_rate": float(y.mean()),
                      "HL_stat": float(hl), "HL_p": float(chi2.sf(hl, 8))}
    # forecasting test of the market-probability assumption
    w = g[(g.margin != 0)].copy()
    w["y"] = (w.margin > 0).astype(float)
    mm = m[m.margin != 0].copy()
    mm["y"] = (mm.margin > 0).astype(float)
    rows = []
    for s in range(2008, 2026):
        te = mm[mm.season == s]
        tr = mm[mm.season < s]
        X = np.column_stack([np.ones(len(tr)), logit(tr.p)])
        beta, _ = logit_irls(X, tr.y.to_numpy())
        hr = w[(w.season < s)].y.mean()
        rows.append(pd.DataFrame({"event_id": te.game_id, "event_time": te.day, "season": s,
                                  "split": "val" if s <= 2015 else "test", "y": te.y, "p__homerate": hr, "p__market": te.p,
                                  "p__market_recal": expit(beta[0] + beta[1] * logit(te.p)), "group__week": f"{s}_" + te.week.astype(str)}))
    pred = pd.concat(rows, ignore_index=True)
    ll = lambda q, c: -(q.y * np.log(q[c]) + (1 - q.y) * np.log(1 - q[c]))
    for sp in ("val", "test"):
        q = pred[pred.split == sp]
        res[f"logloss_{sp}"] = {c[3:]: float(ll(q, c).mean()) for c in ("p__homerate", "p__market", "p__market_recal")}
        res[f"recal_minus_market_{sp}"] = boot_diff(ll(q, "p__market_recal"), ll(q, "p__market"), q.group__week)
    d_, ci = res["recal_minus_market_test"]
    experiment.save(base_meta(
        "REP-E05", "De-vigged NFL moneyline as a calibrated win probability (benchmark study)", ["REP-H05"], "binary",
        ["nflverse games.csv (CC-BY-4.0); closing moneylines used only as the object under test"], pred, "homerate", "market",
        {"homerate": {"description": "prior-season home win rate", "params": "", "complexity": 1},
         "market": {"description": "de-vigged closing moneyline (BENCHMARK, not an APEX model)", "params": "", "complexity": 0},
         "market_recal": {"description": "logistic recalibration of market fitted on prior seasons", "params": "2", "complexity": 2}},
        "Preliminary" if d_ > -0.003 else "Rejected",
        f"Recalibration minus market test log loss {d_:+.4f} (95% CI {ci[0]:+.4f} to {ci[1]:+.4f}).",
        ["Closing market prices are a benchmark only and must never enter an APEX feature set.",
         "nflverse moneylines differ in source from the paper's Sports Insights data.", "Ties excluded from log loss."],
        "Use as the calibration benchmark.", "nfl"), pred)
    return res


def main():
    g = add_categories(games())
    out = {"bye_replication": replicate_bye(g)}
    out["E04"] = bye_experiment(g)
    out["market"] = market(g)
    (RES / "nfl.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
