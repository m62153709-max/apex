"""Independent Kalman margin rating (NBA) for MATH-E18/E19, on games rebuilt from raw ESPN schedules, with its own
filter, its own validation tuning, a future-perturbation test and stronger Elo comparators (trailing home margin).

No mathematics or basketball lab code is imported. `uv run python -m labs.audit.phase2.math_kalman`
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from labs.audit import nba
from labs.audit.stats import logloss, crps
from labs.audit.phase2.math_ensemble import compare
from labs.audit.phase2.math_tennis import cmp_loss


def filt(g, par, cap=20.0, hfa0=3.0):
    """Random-walk team ratings + home advantage. All games of a day are predicted before any is absorbed."""
    s, q, carry, tau, p0 = par
    idx = {t: i for i, t in enumerate(sorted(set(g.home_id) | set(g.away_id)))}
    n = len(idx)
    x = np.r_[np.zeros(n), hfa0]
    C = np.diag(np.r_[np.full(n, p0 ** 2), 1.0])
    mu, var = np.empty(len(g)), np.empty(len(g))
    h, a = g.home_id.map(idx).to_numpy(), g.away_id.map(idx).to_numpy()
    hf = (~g.neutral).to_numpy(float)
    y = (g.home_score - g.away_score).to_numpy(float)
    day = pd.to_datetime(g.day).to_numpy().astype("datetime64[D]").astype(int)
    season = g.season.to_numpy()
    cuts = np.r_[0, np.flatnonzero(np.diff(day)) + 1, len(g)]
    prev_d, prev_s = day[0], season[0]
    team = np.arange(n)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if season[lo] != prev_s:
            x[:n] *= carry
            scale = np.r_[np.full(n, carry), 1.0]
            C *= np.outer(scale, scale)
            C[team, team] += tau ** 2
            C[n, n] += 0.05
        else:
            C[team, team] += q * (day[lo] - prev_d)
            C[n, n] += 1e-4 * (day[lo] - prev_d)
        prev_d, prev_s = day[lo], season[lo]
        H = np.zeros((hi - lo, n + 1))
        r = np.arange(hi - lo)
        H[r, h[lo:hi]] = 1
        H[r, a[lo:hi]] = -1
        H[r, n] = hf[lo:hi]
        mu[lo:hi] = H @ x
        var[lo:hi] = np.einsum("ij,jk,ik->i", H, C, H)
        for k in range(hi - lo):
            v = H[k]
            Cv = C @ v
            S = v @ Cv + s * s
            x += Cv * (np.clip(y[lo + k] - v @ x, -cap, cap) / S)
            C -= np.outer(Cv, Cv) / S
    return mu, var


def main():
    g = nba.games()
    g = g.sort_values(["day", "tip", "game_id"]).reset_index(drop=True)
    e18 = pd.read_parquet("artifacts/predictions/MATH-E18.parquet")
    e19 = pd.read_parquet("artifacts/predictions/MATH-E19.parquet")
    pos = pd.Series(np.arange(len(g)), index=g.game_id.astype("int64"))
    # five 2026-12-13 games are only in ESPN scoreboard snapshots, not the release files read here
    have = e18.event_id.astype("int64").isin(pos.index).to_numpy()
    assert (~have).sum() <= 5
    e18, e19 = e18[have].reset_index(drop=True), e19[have].reset_index(drop=True)
    ids = e18.event_id.astype("int64")
    at = pos.loc[ids].to_numpy()
    assert ((g.home_score > g.away_score).to_numpy()[at] == (e18.y == 1).to_numpy()).all()
    v, t = (e18.split == "val").to_numpy(), (e18.split == "test").to_numpy()
    y = e18.y.to_numpy(float)
    margin = (g.home_score - g.away_score).to_numpy(float)[at]
    out = {"n_games_own_table": int(len(g)), "events_not_in_own_table": int((~have).sum())}

    lab = json.loads(Path("research/experiments/MATH-E19.json").read_text())["models"]["kalman"]["params"]
    labpar = (lab["obs_sd"], lab["drift_var_per_day"], lab["season_carry"], lab["season_sd"], lab["prior_sd"])
    head = g.iloc[:at[v].max() + 1]

    def val_loss(z):
        p = (np.exp(z[0]), np.exp(z[1]), 1 / (1 + np.exp(-z[2])), np.exp(z[3]), np.exp(z[4]))
        m, s = filt(head, p)
        return float(logloss(y[v], norm.cdf(m[at[v]] / np.sqrt(s[at[v]] + p[0] ** 2))).mean())

    z0 = np.array([np.log(13), np.log(.03), 1.0, np.log(3), np.log(4)])
    res = minimize(val_loss, z0, method="Nelder-Mead", options={"maxiter": 500, "xatol": 1e-3, "fatol": 1e-6})
    z = res.x
    own = (np.exp(z[0]), np.exp(z[1]), 1 / (1 + np.exp(-z[2])), np.exp(z[3]), np.exp(z[4]))
    out["own_params"] = dict(zip(["obs_sd", "drift", "carry", "season_sd", "prior_sd"], map(float, np.round(own, 4))))
    out["own_val_log_loss"], out["lab_val_log_loss"] = float(res.fun), lab["val_log_loss"]

    # future perturbation: randomise every margin from a cut date on; earlier predictions must not move
    cut = "2024-01-15"
    g2 = g.astype({"home_score": float, "away_score": float})
    later = (g2.day >= cut).to_numpy()
    rng = np.random.default_rng(1)
    g2.loc[later, "home_score"] = rng.integers(80, 140, later.sum())
    g2.loc[later, "away_score"] = rng.integers(80, 140, later.sum())
    a, b = filt(g, labpar)[0], filt(g2, labpar)[0]
    upto = (g.day <= cut).to_numpy()
    out["perturbation_max_change_up_to_cut"] = float(np.abs(a - b)[upto].max())
    out["perturbation_changed_after_cut"] = bool(np.abs(a - b)[~upto].max() > 0)

    # stronger comparators: lab MOV-Elo difference plus trailing league home margin (strictly earlier days)
    base = pd.read_parquet("artifacts/predictions/BB-E01.parquet").set_index("event_id").loc[e18.event_id]
    elo_p = np.clip(base["p__elo_mov"].to_numpy(float), 1e-6, 1 - 1e-6)
    season = e18.season.to_numpy()
    hm = pd.Series(np.where(g.neutral, np.nan, g.home_score - g.away_score))
    trail = hm.rolling(1230, min_periods=100).mean().shift(1).groupby(g.day).transform("first").to_numpy()
    home_court = (~g.neutral).to_numpy(float)[at]
    trail = np.nan_to_num(trail[at], nan=3.0) * home_court
    # Elo margin signal: logit of the saved MOV-Elo probability
    assert (e19.event_id.to_numpy() == e18.event_id.to_numpy()).all()
    elo_sig = np.log(elo_p / (1 - elo_p))

    def walk_margin(X, train_from):
        mu, sd = np.empty(len(e18)), np.empty(len(e18))
        for s in np.unique(season):
            tr = (season < s) & (season >= s - train_from)
            te = season == s
            if tr.sum() < 500:  # first validation season: no earlier saved predictions to fit on
                tr = season == s
            m = LinearRegression().fit(X[tr], margin[tr])
            mu[te] = m.predict(X[te])
            sd[te] = np.sqrt(np.mean((margin[tr] - m.predict(X[tr])) ** 2))
        return mu, sd

    X = np.column_stack([elo_sig, home_court, trail])
    strong_mu, strong_sd = walk_margin(X, 100)
    recent_mu, recent_sd = walk_margin(X[:, :2], 2)
    pstrong = np.empty(len(e18))
    for s in np.unique(season[t]):
        tr, te = season < s, season == s
        m = LogisticRegression(C=1e6, max_iter=10000).fit(X[tr], y[tr])
        pstrong[te] = m.predict_proba(X[te])[:, 1]

    for label, par in (("lab_params", labpar), ("own_params", own)):
        m, s = filt(g, par)
        m, s = m[at], s[at]
        p = norm.cdf(m / np.sqrt(s + par[0] ** 2))
        sd = float(np.sqrt(np.mean((margin[v] - m[v]) ** 2)))
        sdu = np.sqrt(sd ** 2 - s[v].mean() + s)
        dt = e18[t]
        win = {"vs_lab_elo": compare(dt, p[t], e18.p__elo.to_numpy()[t]),
               "vs_elo_platt": compare(dt, p[t], e18.p__elo_platt.to_numpy()[t]),
               "vs_elo_plus_trailing_hfa": compare(dt, p[t], pstrong[t]),
               "max_abs_diff_vs_lab": float(np.abs(p - e18.p__kalman.to_numpy()).max())}
        lk = crps(margin[t], m[t], sdu[t])
        de = e19[t]
        cont = {"crps": float(lk.mean()),
                "vs_elo_linear": cmp_loss(de, lk, crps(margin[t], e19.mu__elo_linear.to_numpy()[t], e19.sigma__elo_linear.to_numpy()[t])),
                "vs_elo_plus_trailing_hfa": cmp_loss(de, lk, crps(margin[t], strong_mu[t], strong_sd[t])),
                "vs_elo_2season_window": cmp_loss(de, lk, crps(margin[t], recent_mu[t], recent_sd[t])),
                "max_abs_mu_diff_vs_lab": float(np.abs(m - e19.mu__kalman.to_numpy()).max()),
                "by_season": {int(k): round(float(val), 4) for k, val in pd.Series(
                    lk - crps(margin[t], e19.mu__elo_linear.to_numpy()[t], e19.sigma__elo_linear.to_numpy()[t])).groupby(season[t]).mean().items()}}
        out[label] = {"win": win, "margin": cont}
    Path("labs/audit/phase2/math_kalman.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
