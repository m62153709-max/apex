"""REP-E01 (LIT-027 Entine & Small, rest) and REP-E02 (LIT-A01 Leota et al., jet lag). Also reproduces the
original in-sample analyses on the papers' periods and on later seasons."""
import json
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from apex import ROOT, SEED, experiment
from labs.basketball.arenas import home_location, NEUTRAL_CITIES
from labs.replication.a.common import *

RES = ROOT / "labs" / "replication" / "a" / "results"


# ---------- Entine & Small ----------
def entine_design(d, trip=False, split_rest=False):
    keys = sorted({(r.season, t) for r in d.itertuples() for t in (r.home_id, r.away_id)})
    idx = {k: i for i, k in enumerate(keys)}
    first = {s: min(i for k, i in idx.items() if k[0] == s) for s in d.season.unique()}
    n, T = len(d), len(keys)
    theta, delta = np.zeros((n, T)), np.zeros((n, T))
    h = np.array([idx[(s, t)] for s, t in zip(d.season, d.home_id)])
    a = np.array([idx[(s, t)] for s, t in zip(d.season, d.away_id)])
    theta[np.arange(n), h] += 1
    theta[np.arange(n), a] -= 1
    delta[np.arange(n), h] = 1
    theta = np.delete(theta, list(first.values()), axis=1)
    ch, ca = np.minimum(d.rest_h.to_numpy(), 3), np.minimum(d.rest_a.to_numpy(), 3)
    H = np.column_stack([(ch == k).astype(float) for k in (0, 1, 2)])
    A = np.column_stack([(ca == k).astype(float) for k in (0, 1, 2)])
    R = np.column_stack([H, -A]) if split_rest else H - A
    cols = [theta, delta, R]
    if trip:
        t = np.minimum(d.trip_a.to_numpy(), 4)
        cols.append(np.column_stack([(t == k).astype(float) for k in (2, 3, 4)]))
    return np.column_stack(cols), theta.shape[1], T


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    rank = np.linalg.matrix_rank(X)
    s2 = e @ e / (len(y) - rank)
    cov = s2 * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.clip(np.diag(cov), 0, None)), e, len(y) - rank


def logit_irls(X, y, ridge=1e-6, iters=60):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def entine(d, boot=2000):
    d = d[(d.season_type == 2) & d.rest_h.notna() & d.rest_a.notna()]
    y = d.margin.to_numpy(float)
    X, nth, T = entine_design(d)
    b, se, e, df = ols(X, y)
    gamma_w = np.r_[np.zeros(nth), np.full(T, 1 / T), np.zeros(3)]
    pinv = np.linalg.pinv(X.T @ X)
    s2 = e @ e / df
    gamma, gse = float(gamma_w @ b), float(np.sqrt(s2 * gamma_w @ pinv @ gamma_w))
    raw = float(y.mean())
    rng = np.random.default_rng(SEED)
    P = gamma_w @ pinv @ X.T          # gamma = P y
    fit = X @ b
    sh = []
    for _ in range(boot):
        ys = fit + rng.choice(e, len(e))
        sh.append((ys.mean() - P @ ys) / ys.mean())
    Xu, _, _ = entine_design(d, split_rest=True)
    _, _, eu, dfu = ols(Xu, y)
    F = ((e @ e - eu @ eu) / 3) / (eu @ eu / dfu)
    Xt, _, _ = entine_design(d, trip=True)
    bt, set_, _, _ = ols(Xt, y)
    bl, sel = logit_irls(X, (y > 0).astype(float))
    ch, ca = np.minimum(d.rest_h, 3), np.minimum(d.rest_a, 3)
    return {"n": len(d), "home_win_pct": float((y > 0).mean()), "raw_margin": raw,
            "rest_dist_home": [float((ch == k).mean()) for k in range(4)],
            "rest_dist_away": [float((ca == k).mean()) for k in range(4)],
            "beta": b[-3:].tolist(), "beta_se": se[-3:].tolist(), "gamma": gamma,
            "gamma_ci": [gamma - 1.96 * gse, gamma + 1.96 * gse], "pct_from_rest": float((raw - gamma) / raw),
            "pct_from_rest_ci": [float(np.quantile(sh, .025)), float(np.quantile(sh, .975))],
            "F_equal_home_road": float(F), "resid_df": int(df),
            "trip_2_3_4": bt[-3:].tolist(), "trip_se": set_[-3:].tolist(),
            "logit_or": np.exp(bl[-3:]).tolist(),
            "logit_or_ci": [[float(np.exp(bl[i] - 1.96 * sel[i])), float(np.exp(bl[i] + 1.96 * sel[i]))] for i in (-3, -2, -1)]}


# ---------- jet lag ----------
def location(r):
    if r.neutral and r.venue_address_city in NEUTRAL_CITIES:
        return NEUTRAL_CITIES[r.venue_address_city]
    return home_location(r.home_id, r.season)


def add_jetlag(g, include_travel_day=False):
    """Body clock moves 1 h per day of rest toward the local UTC offset of the current game
    (include_travel_day: 1 h per calendar day since the previous game). Positive lag = travelled east."""
    off, clock, last = {}, {}, {}
    jh, ja, trav_h, tip = [], [], [], []
    for r in g.itertuples():
        tz = ZoneInfo(location(r)[2])
        t = pd.Timestamp(r.date).tz_convert(tz)
        o = pd.Timestamp(r.day).replace(hour=19).tz_localize(tz).utcoffset().total_seconds() / 3600
        tip.append(t.hour)
        for side, team, out in (("h", r.home_id, jh), ("a", r.away_id, ja)):
            k = (r.season, team)
            if k not in clock:
                out.append(np.nan)
                clock[k], last[k], off[k] = o, r.day, o
                if side == "h":
                    trav_h.append(np.nan)
                continue
            gap = (r.day - last[k]).days
            adj = gap if include_travel_day else max(gap - 1, 0)
            clock[k] += float(np.clip(o - clock[k], -adj, adj))
            out.append(o - clock[k])
            if side == "h":
                trav_h.append(o - off[k])
            last[k], off[k] = r.day, o
    g["lag_h"], g["lag_a"], g["travel_h"], g["tip_hour"] = jh, ja, trav_h, tip
    return g


def lmm(y, X, factors):
    """REML linear mixed model with crossed random intercepts. Returns (beta, se)."""
    Z = np.column_stack([pd.get_dummies(f).to_numpy(float) for f in factors])
    sizes = [len(np.unique(f)) for f in factors]
    n, p = X.shape
    XtX, XtZ, ZtZ, Xty, Zty, yty = X.T @ X, X.T @ Z, Z.T @ Z, X.T @ y, Z.T @ y, y @ y

    def solve(lv):
        G = np.concatenate([np.full(k, np.exp(v)) for k, v in zip(sizes, lv)])
        M = ZtZ + np.diag(1 / G)
        L = np.linalg.cholesky(M)
        W = np.linalg.solve(L, np.column_stack([XtZ.T, Zty]))
        WX, Wy = W[:, :p], W[:, p]
        A, c, yy = XtX - WX.T @ WX, Xty - WX.T @ Wy, yty - Wy @ Wy
        beta = np.linalg.solve(A, c)
        rss = yy - c @ beta
        logdet = 2 * np.log(np.diag(L)).sum() + np.log(G).sum()
        dev = (n - p) * np.log(rss / (n - p)) + logdet + np.linalg.slogdet(A)[1]
        return dev, beta, np.sqrt(np.diag(np.linalg.inv(A)) * rss / (n - p))

    r = minimize(lambda v: solve(v)[0], np.full(len(factors), -3.0), method="L-BFGS-B",
                 bounds=[(-14, 3)] * len(factors))
    return solve(r.x)[1:]


def leota(d, fe_team_season=False):
    d = d[(d.season_type == 2) & d.lag_h.notna() & d.lag_a.notna()]
    d = d[~((d.season == 2020) & (d.day >= "2020-07-01"))]
    out = {"n": len(d)}
    for side, sign, lag, team, opp in (("home", 1, "lag_h", "home_id", "away_id"), ("away", -1, "lag_a", "away_id", "home_id")):
        L = d[lag].to_numpy()
        east, west = L >= 1, L <= -1
        res = {"n_none_west_east": [int((~east & ~west).sum()), int(west.sum()), int(east.sum())],
               "n_abs3": int((np.abs(L) >= 3).sum())}
        for name, y in (("margin", sign * d.margin.to_numpy(float)), ("win", (sign * d.margin.to_numpy() > 0).astype(float))):
            res[f"raw_{name}_none_west_east"] = [float(y[~east & ~west].mean()), float(y[west].mean()), float(y[east].mean())]
            X = np.column_stack([np.ones(len(d)), west.astype(float), east.astype(float)])
            if fe_team_season:
                D = [pd.get_dummies(d.season.astype(str) + "_" + d[c].astype(str)).to_numpy(float) for c in (team, opp)]
                X2 = np.column_stack([X[:, 1:], *D])
                b, se, _, _ = ols(X2, y)
                beta, ses = b[:2], se[:2]
            else:
                beta, ses = lmm(y, X, [d[team].to_numpy(), d[opp].to_numpy(), d.tip_hour.to_numpy()])
                beta, ses = beta[1:], ses[1:]
            res[f"{name}_west"], res[f"{name}_east"] = [float(beta[0]), float(ses[0])], [float(beta[1]), float(ses[1])]
        out[side] = res
    return out


def main():
    RES.mkdir(exist_ok=True)
    g = add_jetlag(add_rest(nba_games()))
    alt = add_jetlag(add_rest(nba_games()), include_travel_day=True)

    ent = {"2005-2006 (paper)": entine(g[g.season.isin([2005, 2006])]),
           "2007-2026 pooled": entine(g[g.season.between(2007, 2026)], boot=500)}
    for s in range(2007, 2027, 4):
        ent[f"{s}-{s+3}"] = entine(g[g.season.between(s, s + 3)], boot=500)

    jl = {}
    for label, df in (("rest days only (primary)", g), ("travel day adjusts", alt)):
        p = df[df.season.between(2012, 2021)]
        jl[f"2012-2021 {label}"] = leota(p)
    jl["2012-2021 team-season FE"] = leota(g[g.season.between(2012, 2021)], fe_team_season=True)
    jl["2022-2026"] = leota(g[g.season.between(2022, 2026)])
    jl["2022-2026 team-season FE"] = leota(g[g.season.between(2022, 2026)], fe_team_season=True)
    jl["2005-2011 team-season FE"] = leota(g[g.season.between(2005, 2011)], fe_team_season=True)
    (RES / "sched_insample.json").write_text(json.dumps({"entine": ent, "leota": jl}, indent=1))

    # ---------- forecasting ----------
    r = g[g.season_type == 2].reset_index(drop=True)
    r["home_court"] = (~r.neutral).astype(float)
    VAL, TEST = range(2019, 2023), range(2023, 2027)
    params, val_mse = tune_decay(r, VAL)
    r["m0"] = decay_ridge(r, *params, range(2005, 2027))
    ch, ca = np.minimum(r.rest_h, 3), np.minimum(r.rest_a, 3)
    rest = []
    for k in (0, 1, 2):
        r[f"rest{k}"] = (ch == k).astype(float) - (ca == k).astype(float)
        rest.append(f"rest{k}")
    r["he"], r["hw"] = (r.lag_h >= 1).astype(float), (r.lag_h <= -1).astype(float)
    r["ae"], r["aw"] = (r.lag_a >= 1).astype(float), (r.lag_a <= -1).astype(float)
    score = list(VAL) + list(TEST)
    out = {}
    for name, feats in (("decay", []), ("rest", rest), ("jetlag_only", ["he", "hw", "ae", "aw"]),
                        ("rest_jetlag", rest + ["he", "hw", "ae", "aw"])):
        out[name] = second_stage(r, feats, score)
    keep = r.season.isin(score).to_numpy()
    d = r[keep]
    pred = pd.DataFrame({"event_id": d.game_id.astype(str), "event_time": d.day, "season": d.season,
                         "split": np.where(d.season.isin(list(VAL)), "val", "test"), "y": d.margin.astype(float)})
    for name, (mu, sd) in out.items():
        pred[f"mu__{name}"], pred[f"sigma__{name}"] = mu[keep], sd[keep]

    def compare(a, b):
        res = {}
        for sp in ("val", "test"):
            q = pred[pred.split == sp]
            res[sp] = {"mse_" + a: float(np.mean((q.y - q[f"mu__{a}"]) ** 2)),
                       "mse_" + b: float(np.mean((q.y - q[f"mu__{b}"]) ** 2)),
                       "diff_ci": boot_diff((q.y - q[f"mu__{a}"]) ** 2, (q.y - q[f"mu__{b}"]) ** 2, q.event_time)}
        return res

    c1, c2 = compare("rest", "decay"), compare("rest_jetlag", "rest")
    # final-fit coefficients (all seasons) for the write-up
    X = np.column_stack([np.ones(len(r))] + [r[f].to_numpy(float) for f in rest + ["he", "hw", "ae", "aw"]])
    ok = r.season.between(2005, 2026).to_numpy()
    b, se, _, _ = ols(X[ok], (r.margin - r.m0).to_numpy()[ok])
    coefs = {n: [float(v), float(s)] for n, v, s in zip(["const"] + rest + ["he", "hw", "ae", "aw"], b, se)}
    (RES / "sched_forecast.json").write_text(json.dumps(
        {"decay_params_tau_carry_lambda": params, "val_mse_m0": val_mse, "E01": c1, "E02": c2, "stage2_coefs": coefs}, indent=1))

    def status(c):
        d_, ci = c["test"]["diff_ci"]
        return "Preliminary" if (d_ <= -0.3 and ci[1] < 0) else ("Inconclusive" if ci[0] < 0 else "Rejected")

    def text(c):
        d_, ci = c["test"]["diff_ci"]
        return f"Test MSE change {d_:+.3f} pts^2 (date-block 95% CI {ci[0]:+.3f} to {ci[1]:+.3f}); pre-registered minimum -0.3."

    src = ["sportsdataverse-data espn_nba_schedules (CC-BY-4.0)"]
    weak = ["Test seasons 2023-2026 were already seen by Phase I labs.",
            "Baseline has team ratings only: no injuries, line-ups or market information."]
    desc = {"decay": {"description": "walk-forward decay-weighted ridge margin + intercept", "params": list(params), "complexity": 31},
            "rest": {"description": "decay + Entine rest dummies (0/1/2 days)", "params": "OLS on prior seasons", "complexity": 34},
            "jetlag_only": {"description": "decay + east/west jet-lag indicators", "params": "OLS on prior seasons", "complexity": 35},
            "rest_jetlag": {"description": "decay + rest + jet lag", "params": "OLS on prior seasons", "complexity": 38}}
    experiment.save(base_meta("REP-E01", "NBA rest dummies as a margin-forecast increment (Entine & Small)", ["REP-H01"],
                              "continuous", src, pred, "decay", "rest", desc, status(c1), text(c1), weak,
                              "Carry back-to-back term as the only schedule input.", "sched"), pred)
    experiment.save(base_meta("REP-E02", "NBA east/west jet lag beyond rest (Leota et al.)", ["REP-H02"],
                              "continuous", src, pred, "rest", "rest_jetlag", desc, status(c2), text(c2),
                              weak + ["Jet lag assumes teams adapt 1 h per rest day and stay in the last game city."],
                              "Do not add jet lag unless prospective evidence appears.", "sched"), pred)
    print(json.dumps({"params": params, "E01": c1, "E02": c2, "coefs": coefs}, indent=1))
    print(json.dumps(ent["2005-2006 (paper)"], indent=1))
    print(json.dumps(jl["2012-2021 rest days only (primary)"], indent=1))


if __name__ == "__main__":
    main()
