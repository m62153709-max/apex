"""REP-E03 (LIT-055, Manner 2015): homoscedastic OLS, heteroscedastic MLE and AR(1) state-space NBA models."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, f as fdist, chi2
from apex import experiment
from labs.replication.a.common import *
from labs.replication.a.sched import RES


def season_frame(g, s):
    d = g[g.season == s].reset_index(drop=True)
    ids = {t: i for i, t in enumerate(sorted(set(d.home_id) | set(d.away_id)))}
    h, a = d.home_id.map(ids).to_numpy(), d.away_id.map(ids).to_numpy()
    n, T = len(d), len(ids)
    X = np.zeros((n, T + 2))
    X[:, 0] = (~d.neutral).astype(float)
    X[:, 1] = (d.rest_h == 0).astype(float) - (d.rest_a == 0).astype(float)
    X[np.arange(n), 2 + h] += 1
    X[np.arange(n), 2 + a] -= 1
    X = np.delete(X, 2, axis=1)          # first team strength = 0
    kh, ka, cnt = np.zeros(n, int), np.zeros(n, int), {}
    for i in range(n):
        for t, out in ((h[i], kh), (a[i], ka)):
            out[i] = cnt.get(t, 0)
            cnt[t] = out[i] + 1
    return d, X, d.margin.to_numpy(float), h, a, kh, ka, T


def fit_ols(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, np.mean((y - X @ b) ** 2)


def wls(X, y, v):
    Xw = X / v[:, None]
    cov = np.linalg.pinv(Xw.T @ X)
    return cov @ (Xw.T @ y), cov


def fit_het(X, y, h, a, T, start=None, rounds=8):
    lv = np.full(T, np.log(fit_ols(X, y)[1] / 2)) if start is None else start.copy()
    for _ in range(rounds):
        v = np.exp(lv)[h] + np.exp(lv)[a]
        b, cov = wls(X, y, v)
        e2 = (y - X @ b) ** 2

        def nll(l):
            s = np.exp(l)
            v = s[h] + s[a]
            gv = 0.5 * (1 / v - e2 / v ** 2)
            grad = (np.bincount(h, gv, T) + np.bincount(a, gv, T)) * s
            return 0.5 * np.sum(np.log(v) + e2 / v), grad

        new = minimize(nll, lv, jac=True, method="L-BFGS-B", bounds=[(0.0, 7.0)] * T).x
        done = np.abs(new - lv).max() < 1e-3
        lv = new
        if done:
            break
    v = np.exp(lv)[h] + np.exp(lv)[a]
    b, cov = wls(X, y, v)
    return b, cov, lv, -0.5 * np.sum(np.log(2 * np.pi * v) + (y - X @ b) ** 2 / v)


# ---- dynamic model: exact Gaussian marginal likelihood of the AR(1) strengths ----
def shared_structure(h, a, kh, ka):
    """For each pair of games: list of (sign, lag) terms from teams they share."""
    teams = np.column_stack([h, a])
    ks = np.column_stack([kh, ka])
    terms = []
    for p, sp in ((0, 1), (1, -1)):
        for q, sq in ((0, 1), (1, -1)):
            same = teams[:, p][:, None] == teams[:, q][None, :]
            lag = np.abs(ks[:, p][:, None] - ks[:, q][None, :])
            terms.append((same, sp * sq, lag))
    return terms


def dyn_cov(terms, phi, s2, q2):
    n = terms[0][0].shape[0]
    V = np.eye(n) * s2
    var = q2 / (1 - phi ** 2)
    for same, sign, lag in terms:
        V[same] += sign * var * phi ** lag[same]
    return V


def dyn_nll(theta, X, y, terms, idx):
    phi, s2, q2 = theta[0], np.exp(theta[1]), np.exp(theta[2])
    V = dyn_cov(terms, phi, s2, q2)[np.ix_(idx, idx)]
    L = np.linalg.cholesky(V)
    Z = np.linalg.solve(L, np.column_stack([X[idx], y[idx]]))
    b = np.linalg.lstsq(Z[:, :-1], Z[:, -1], rcond=None)[0]
    r = Z[:, -1] - Z[:, :-1] @ b
    return np.log(np.diag(L)).sum() + 0.5 * r @ r


def fit_dyn(X, y, terms, idx, start=(0.5, np.log(130.), np.log(2.))):
    r = minimize(dyn_nll, np.array(start), args=(X, y, terms, idx), method="L-BFGS-B",
                 bounds=[(0.0, 0.995), (np.log(60), np.log(250)), (np.log(1e-4), np.log(40))])
    return r.x, r.fun


def dyn_predict(theta, X, y, terms, tr, te):
    V = dyn_cov(terms, theta[0], np.exp(theta[1]), np.exp(theta[2]))
    L = np.linalg.cholesky(V[np.ix_(tr, tr)])
    Z = np.linalg.solve(L, np.column_stack([X[tr], y[tr]]))
    b = np.linalg.lstsq(Z[:, :-1], Z[:, -1], rcond=None)[0]
    C = np.linalg.solve(L, V[np.ix_(tr, te)])
    mu = X[te] @ b + C.T @ (Z[:, -1] - Z[:, :-1] @ b)
    var = np.diag(V)[te] - (C ** 2).sum(0)
    return mu, np.sqrt(np.clip(var, 60, None))


def forecast_season(g, s):
    d, X, y, h, a, kh, ka, T = season_frame(g, s)
    reg = np.flatnonzero(d.season_type == 2)
    po = np.flatnonzero(d.season_type == 3)
    terms = shared_structure(h, a, kh, ka)
    half = d.day.iloc[reg[len(reg) // 2]]
    rows, lv, theta, last_fit = [], None, None, None
    days = d.day.iloc[reg]
    for day in sorted(days[days >= half].unique()):
        tr = reg[(days < day).to_numpy()]
        te = reg[(days == day).to_numpy()]
        bo, s2 = fit_ols(X[tr], y[tr])
        bh, _, lv, _ = fit_het(X[tr], y[tr], h[tr], a[tr], T, lv, rounds=3)
        if last_fit is None or (day - last_fit).days >= 21:
            theta, _ = fit_dyn(X, y, terms, tr, theta if theta is not None else (0.5, np.log(130.), np.log(2.)))
            last_fit = day
        md, sdd = dyn_predict(theta, X, y, terms, tr, te)
        v = np.exp(lv)
        for j, i in enumerate(te):
            rows.append((d.game_id.iloc[i], d.day.iloc[i], s, "reg", y[i], X[i] @ bo, np.sqrt(s2), X[i] @ bh,
                         np.sqrt(v[h[i]] + v[a[i]]), md[j], sdd[j]))
    # play-offs: static parameters from the regular season; dynamic filter keeps updating
    bo, s2 = fit_ols(X[reg], y[reg])
    bh, _, lv, _ = fit_het(X[reg], y[reg], h[reg], a[reg], T)
    theta, _ = fit_dyn(X, y, terms, reg, theta)
    for day in sorted(d.day.iloc[po].unique()):
        te = po[(d.day.iloc[po] == day).to_numpy()]
        tr = np.flatnonzero(d.day < day)
        md, sdd = dyn_predict(theta, X, y, terms, tr, te)
        v = np.exp(lv)
        for j, i in enumerate(te):
            rows.append((d.game_id.iloc[i], d.day.iloc[i], s, "po", y[i], X[i] @ bo, np.sqrt(s2), X[i] @ bh,
                         np.sqrt(v[h[i]] + v[a[i]]), md[j], sdd[j]))
    print("forecast season", s, flush=True)
    return rows


def insample(g, s):
    d, X, y, h, a, kh, ka, T = season_frame(g, s)
    reg = np.flatnonzero(d.season_type == 2)
    Xr, yr, hr, ar = X[reg], y[reg], h[reg], a[reg]
    bo, s2 = fit_ols(Xr, yr)
    n, p = Xr.shape
    cov = np.linalg.pinv(Xr.T @ Xr) * s2 * n / (n - p)
    e2 = (yr - Xr @ bo) ** 2
    Z = np.zeros((n, T))
    Z[np.arange(n), hr] += 1
    Z[np.arange(n), ar] += 1
    r1 = e2 - Z @ np.linalg.lstsq(Z, e2, rcond=None)[0]
    ssr0, ssr1 = ((e2 - e2.mean()) ** 2).sum(), (r1 ** 2).sum()
    F = ((ssr0 - ssr1) / (T - 1)) / (ssr1 / (n - T))
    bh, covh, lv, ll1 = fit_het(Xr, yr, hr, ar, T, rounds=15)
    ll0 = -0.5 * n * (np.log(2 * np.pi * s2) + 1)
    terms = shared_structure(h, a, kh, ka)
    theta, _ = fit_dyn(X, y, terms, reg)
    return {"n": int(n), "ols_home": [float(bo[0]), float(np.sqrt(cov[0, 0]))],
            "ols_b2b": [float(bo[1]), float(np.sqrt(cov[1, 1]))], "mle_home": [float(bh[0]), float(np.sqrt(covh[0, 0]))],
            "mle_b2b": [float(bh[1]), float(np.sqrt(covh[1, 1]))], "sigma2": float(s2 * n / (n - p)),
            "het_F_p": float(fdist.sf(F, T - 1, n - T)), "het_LR_p": float(chi2.sf(2 * (ll1 - ll0), T - 1)),
            "dyn_phi": float(theta[0]), "dyn_sigma2": float(np.exp(theta[1])), "dyn_q2": float(np.exp(theta[2]))}


def pooled(g, seasons):
    """Pooled static OLS with team-season effects, and the paper's per-team scalar Kalman filter."""
    d = g[g.season.isin(seasons) & (g.season_type == 2)].reset_index(drop=True)
    hk = list(zip(d.season, d.home_id))
    ak = list(zip(d.season, d.away_id))
    keys = sorted(set(hk) | set(ak))
    ix = {k: i for i, k in enumerate(keys)}
    n = len(d)
    X = np.zeros((n, len(keys) + 2))
    home = (~d.neutral).astype(float).to_numpy()
    b2b = ((d.rest_h == 0).astype(float) - (d.rest_a == 0).astype(float)).to_numpy()
    X[:, 0], X[:, 1] = home, b2b
    X[np.arange(n), [2 + ix[k] for k in hk]] += 1
    X[np.arange(n), [2 + ix[k] for k in ak]] -= 1
    y = d.margin.to_numpy(float)
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    s2 = ((y - X @ b) ** 2).sum() / (n - np.linalg.matrix_rank(X))
    games = list(zip(d.home_id.to_numpy(), d.away_id.to_numpy(), d.season.to_numpy(), y, home, b2b))

    def nll(t):
        lam, alpha, phi = t[0], t[1], t[2]
        s2e, q2, fg = t[3], t[4], t[5]
        beta, P, seen, ll = {}, {}, set(), 0.0
        for hi, ai, s, yy, hm, bb in games:
            pr = []
            for tm in (hi, ai):
                if tm not in beta:
                    beta[tm], P[tm] = 0.0, q2 / max(1 - phi * phi, 1e-6)
                    seen.add((s, tm))
                    pr.append((beta[tm], P[tm]))
                    continue
                extra = 0.0
                if (s, tm) not in seen:
                    extra = fg
                    seen.add((s, tm))
                pr.append((phi * beta[tm], phi * phi * P[tm] + q2 + extra))
            (bh_, Ph), (ba_, Pa) = pr
            V = Ph + Pa + s2e
            e = yy - (lam * hm + alpha * bb + bh_ - ba_)
            ll += 0.5 * (np.log(2 * np.pi * V) + e * e / V)
            beta[hi], P[hi] = bh_ + e * Ph / V, Ph - Ph * Ph / V
            beta[ai], P[ai] = ba_ - e * Pa / V, Pa - Pa * Pa / V
        return ll

    r = minimize(nll, [3.0, -1.5, 0.99, 130.0, 0.1, 10.0], method="L-BFGS-B",
                 bounds=[(0, 8), (-6, 2), (0.5, 0.9999), (60, 250), (1e-4, 20), (0, 100)])
    return {"n": n, "home": [float(b[0]), float(np.sqrt(s2 * XtXi[0, 0]))], "b2b": [float(b[1]), float(np.sqrt(s2 * XtXi[1, 1]))],
            "kalman_home_b2b_phi_sigma2_q2_fg": r.x.tolist()}


def table(d):
    out = {}
    for m in [c[4:] for c in d.columns if c.startswith("mu__")]:
        e = d.y - d[f"mu__{m}"]
        out[m] = {"n": len(d), "mse": float((e ** 2).mean()), "mae": float(e.abs().mean()),
                  "correct": float(((d[f"mu__{m}"] > 0) == (d.y > 0)).mean())}
    return out


def main():
    g = add_rest(nba_games())
    ins = {s: insample(g, s) for s in (2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2018, 2022, 2025, 2026)}
    pool = {"2007-2014": pooled(g, range(2007, 2015)), "2015-2026": pooled(g, range(2015, 2027))}
    print("insample done", flush=True)
    rows = []
    for s in range(2007, 2027):
        rows += forecast_season(g, s)
    f = pd.DataFrame(rows, columns=["event_id", "event_time", "season", "stage", "y", "mu__ols", "sigma__ols",
                                    "mu__het", "sigma__het", "mu__dyn", "sigma__dyn"])
    r = g.copy()
    r["home_court"] = (~r.neutral).astype(float)
    # tuned outside comparator: same second-half games define the validation score
    ids = set(f[(f.stage == "reg") & (f.season <= 2014)].event_id)
    params, _ = tune_decay(r, range(2007, 2015), mask=r.game_id.isin(ids).to_numpy())
    m0 = decay_ridge(r, *params, range(2007, 2027))
    f["mu__decay"] = f.event_id.map(dict(zip(r.game_id, m0)))
    sd = np.std((f.y - f.mu__decay)[(f.season <= 2014) & (f.stage == "reg")])
    f["sigma__decay"] = sd
    res = {"insample": ins, "pooled": pool, "decay_params": params}
    for label, q in (("paper_2007_2014", f.season <= 2014), ("extension_2015_2026", f.season >= 2015)):
        for st in ("reg", "po"):
            res[f"{label}_{st}"] = table(f[q & (f.stage == st)])
    pred = f[f.stage == "reg"].drop(columns="stage").copy()
    pred["split"] = np.where(pred.season <= 2014, "val", "test")
    pred["event_id"] = pred.event_id.astype(str)
    for a in ("het", "dyn", "decay"):
        for sp in ("val", "test"):
            q = pred[pred.split == sp]
            res[f"{a}_minus_ols_{sp}"] = boot_diff((q.y - q[f"mu__{a}"]) ** 2, (q.y - q.mu__ols) ** 2, q.event_time)
    (RES / "manner.json").write_text(json.dumps(res, indent=1))
    d_, ci = res["dyn_minus_ols_test"]
    interp = (f"Dynamic minus OLS test MSE {d_:+.3f} (95% CI {ci[0]:+.3f} to {ci[1]:+.3f}); het minus OLS "
              f"{res['het_minus_ols_test'][0]:+.3f}; pre-registered meaningful difference 0.5.")
    models = {"ols": {"description": "static strengths + home + back-to-back, within season", "params": "OLS", "complexity": 31},
              "het": {"description": "team-specific variances, MLE", "params": "MLE", "complexity": 61},
              "dyn": {"description": "AR(1) strengths, exact Gaussian ML, hyperparameters every 21 days", "params": "phi,sigma2,q2", "complexity": 34},
              "decay": {"description": "tuned decay-weighted ridge using previous season", "params": list(params), "complexity": 31}}
    status = "Preliminary" if abs(d_) < 0.5 and abs(res["het_minus_ols_test"][0]) < 0.5 else "Inconclusive"
    experiment.save(base_meta("REP-E03", "Manner: heteroscedasticity and dynamics vs static NBA margin model", ["REP-H03"],
                              "continuous", ["sportsdataverse-data espn_nba_schedules (CC-BY-4.0)"], pred, "ols", "dyn", models,
                              status, interp,
                              ["Test seasons 2023-2026 were already seen by Phase I labs.",
                               "No betting spreads for the NBA, so the paper's market comparison and combination are not replicated.",
                               "Dynamic model is exact ML (the paper used an approximate scalar Kalman filter) and ties team innovation variances."],
                              "Use decay-weighted multi-season strengths as the NBA baseline.", "manner"), pred)
    print(json.dumps({k: v for k, v in res.items() if k != "insample"}, indent=1))
    print(json.dumps(ins, indent=0))


if __name__ == "__main__":
    main()
