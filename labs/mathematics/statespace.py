"""MATH-E16..E19 (Kalman margin ratings vs tuned Elo) and MATH-E20/E21 (rating-uncertainty variance).

State = team ratings (points) plus home advantage. Observation: margin = r_home - r_away + h*(not neutral) + noise.
All games on one date are predicted before any of that date's results are used.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from apex import PROCESSED, RAW, experiment, metrics as M
from labs.football import features as F
from labs.mathematics.common import HERE, logit, save, md
from labs.mathematics.recal_ensemble import platt

CFG = {"nfl": {"hfa0": 2.5, "caps": [21.0, 28.0, np.inf], "start": [13.0, 0.05, 0.6, 3.0, 5.0]},
       "nba": {"hfa0": 3.0, "caps": [20.0, 30.0, np.inf], "start": [12.0, 0.05, 0.7, 3.0, 5.0]}}


def games(sport):
    if sport == "nfl":
        g = pd.read_csv(RAW / "nfl" / "games.csv")
        for c in ("home_team", "away_team"):
            g[c] = g[c].replace(F.OLD)
        g = g.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)
        g = pd.DataFrame({"id": g.game_id.astype(str), "date": pd.to_datetime(g.gameday), "season": g.season,
                          "h": g.home_team, "a": g.away_team, "margin": g.result,
                          "neutral": (g.location == "Neutral").astype(float)})
    else:
        g = pd.read_parquet(PROCESSED / "basketball" / "nba_features_base.parquet")
        done = g.completed.to_numpy(bool) & (g.tip <= pd.Timestamp("2026-12-14T01:00Z")).to_numpy()
        g = pd.DataFrame({"id": g.game_id.astype(str), "date": pd.to_datetime(g.date_et), "season": g.season,
                          "h": g.home_id, "a": g.away_id, "margin": (g.home_score - g.away_score).where(done),
                          "neutral": g.neutral.astype(float), "tip": g.tip}).sort_values(["date", "tip", "id"])
    return g.reset_index(drop=True)


def kalman(g, par, hfa0, cap=np.inf):
    """par = (obs sd, drift var per day, season carry, season innovation sd, prior sd).
    Returns pre-game predictive mean and state variance x'Px (observation variance excluded)."""
    s, q, carry, tau, p0 = par
    teams = {t: i for i, t in enumerate(pd.unique(pd.concat([g.h, g.a])))}
    n = len(teams)
    r = np.zeros(n + 1)
    r[n] = hfa0
    P = np.eye(n + 1) * p0 ** 2
    P[n, n] = 1.0
    hi, ai = g.h.map(teams).to_numpy(), g.a.map(teams).to_numpy()
    y, neu, season = g.margin.to_numpy(float), g.neutral.to_numpy(float), g.season.to_numpy()
    day = g.date.to_numpy().astype("datetime64[D]").astype(int)
    mu, var = np.empty(len(g)), np.empty(len(g))
    starts = np.r_[0, np.flatnonzero(np.diff(day)) + 1, len(g)]
    last_day, last_season = day[0], season[0]
    diag = np.arange(n)
    for a, b in zip(starts[:-1], starts[1:]):
        if season[a] != last_season:
            r[:n] *= carry
            P[:n, :] *= carry
            P[:, :n] *= carry
            P[diag, diag] += tau ** 2
            P[n, n] += 0.05
            last_season = season[a]
        else:
            P[diag, diag] += q * (day[a] - last_day)
            P[n, n] += 1e-4 * (day[a] - last_day)
        last_day = day[a]
        for i in range(a, b):
            h, w, k = hi[i], ai[i], 1.0 - neu[i]
            mu[i] = r[h] - r[w] + k * r[n]
            Px = P[:, h] - P[:, w] + k * P[:, n]
            var[i] = Px[h] - Px[w] + k * Px[n]
        for i in range(a, b):
            if not np.isfinite(y[i]):
                continue
            h, w, k = hi[i], ai[i], 1.0 - neu[i]
            Px = P[:, h] - P[:, w] + k * P[:, n]
            S = Px[h] - Px[w] + k * Px[n] + s * s
            e = y[i] - (r[h] - r[w] + k * r[n])
            e = min(max(e, -cap), cap)
            r += Px * (e / S)
            P -= np.outer(Px, Px / S)
    return mu, var


def unpack(z):
    return (np.exp(z[0]), np.exp(z[1]), 1 / (1 + np.exp(-z[2])), np.exp(z[3]), np.exp(z[4]))


def pack(p):
    return np.array([np.log(p[0]), np.log(p[1]), np.log(p[2] / (1 - p[2])), np.log(p[3]), np.log(p[4])])


def tune(g, sport, val_ids, val_y):
    """Minimise validation win log loss. Only games up to the last validation date are touched."""
    pos = pd.Series(np.arange(len(g)), index=g.id).loc[val_ids].to_numpy()
    h = g.iloc[: pos.max() + 1]
    c = CFG[sport]

    def loss(z, cap):
        mu, var = kalman(h, unpack(z), c["hfa0"], cap)
        p = norm.cdf(mu[pos] / np.sqrt(var[pos] + unpack(z)[0] ** 2))
        return M.log_loss(val_y, p)

    best = None
    alt = [c["start"][0], 0.01, 0.9, 2.0, 4.0]  # second start guards against collapsed local optima
    for cap in c["caps"]:
        for start in (c["start"], alt):
            res = minimize(loss, pack(start), args=(cap,), method="Nelder-Mead",
                           options={"maxiter": 350, "xatol": 1e-3, "fatol": 1e-6})
            print(sport, "cap", cap, "val log loss", round(res.fun, 5), np.round(unpack(res.x), 4), flush=True)
            if best is None or res.fun < best[0]:
                best = (res.fun, res.x, cap)
    return unpack(best[1]), best[2], best[0]


def elo_margin_nfl(ids, y, season_of):
    """Walk-forward linear map margin ~ lab NFL Elo difference (lab config)."""
    cfg = json.loads((HERE.parent / "football" / "config.json").read_text())
    g = F.load_games()
    diff = pd.Series(F.elo_run(g, **cfg["elo"])[0], index=g.game_id)
    d = g[g.result.notna()]
    x_all, y_all, s_all = diff.loc[d.game_id].to_numpy(), d.result.to_numpy(float), d.season.to_numpy()
    mu, sd = np.empty(len(ids)), np.empty(len(ids))
    for s in np.unique(season_of):
        tr = s_all < s
        X = np.column_stack([np.ones(tr.sum()), x_all[tr]])
        b = np.linalg.lstsq(X, y_all[tr], rcond=None)[0]
        m = season_of == s
        mu[m] = b[0] + b[1] * diff.loc[ids[m]].to_numpy()
        sd[m] = np.sqrt(np.mean((y_all[tr] - X @ b) ** 2))
    return mu, sd


def run(sport, ids_exp):
    e_win, e_margin, u_exp = ids_exp
    win_src, elo_name = ("NFL-E01", "elo") if sport == "nfl" else ("BB-E01", "elo_mov")
    meta, w = experiment.load(win_src)
    w = w[["event_id", "event_time", "season", "split", "y", f"p__{elo_name}"]].reset_index(drop=True)
    g = games(sport)
    assert set(w.event_id) <= set(g.id)
    v = w.split == "val"
    par, cap, val_ll = tune(g, sport, w.event_id[v].to_numpy(), w.y[v].to_numpy(float))
    hfa0 = CFG[sport]["hfa0"]
    mu, var = kalman(g, par, hfa0, cap)
    mu0, var0 = kalman(g, (par[0], 0.0, 1.0, 0.0, par[4]), hfa0, cap)
    k = pd.DataFrame({"mu": mu, "var": var, "mu0": mu0, "var0": var0, "margin": g.margin.to_numpy(),
                      "season": g.season.to_numpy()}, index=g.id)
    pars = dict(zip(["obs_sd", "drift_var_per_day", "season_carry", "season_sd", "prior_sd"],
                    [round(float(x), 5) for x in par]))
    pars.update({"cap": None if np.isinf(cap) else cap, "val_log_loss": round(val_ll, 5)})
    weak = ("Test blocks already scored for the Elo comparators by the source labs. Gaussian margin assumption; "
            "no roster, QB or rest information (same inputs as margin Elo). Kalman tuning budget (continuous "
            "optimiser) exceeds the Elo grid search.")

    a = k.loc[w.event_id]
    win = w[["event_id", "event_time", "season", "split", "y"]].copy()
    win["p__elo"] = w[f"p__{elo_name}"]
    win["p__kalman"] = norm.cdf(a.mu / np.sqrt(a["var"] + par[0] ** 2)).astype(float)
    win["p__kalman_static"] = norm.cdf(a.mu0 / np.sqrt(a.var0 + par[0] ** 2)).astype(float)
    pe = win["p__elo"].to_numpy(float)
    vv = v.to_numpy()
    win["p__elo_platt"], _ = platt(pe[vv], win.y.to_numpy(float)[vv], pe)
    save(e_win, meta, sport, f"Kalman margin rating vs tuned Elo ({sport.upper()} win probability)", "binary", win,
         "elo", "kalman",
         {"elo": md(f"{win_src} {elo_name} as saved"), "kalman": md("Kalman/Bayesian dynamic margin rating", "medium", pars),
          "elo_platt": md("lab Elo with val-fitted Platt map"),
          "kalman_static": md("same filter with no drift or season reversion (static partial pooling)")},
         ["MATH-H03"], 0.002, "statespace", weak,
         ablations=[{"removed": "rating drift and season reversion", "model": "kalman_static", "note": "vs kalman"}])

    # margin distribution on the continuous event set (ties included)
    if sport == "nfl":
        cmeta, c = experiment.load("NFL-E05")
        c = c[["event_id", "event_time", "season", "split", "y"]].reset_index(drop=True)
        em, es = elo_margin_nfl(c.event_id.to_numpy(), c.y.to_numpy(float), c.season.to_numpy())
    else:
        cmeta, c = experiment.load("BB-E02")
        em, es = c["mu__elo_linear"].to_numpy(float), c["sigma__elo_linear"].to_numpy(float)
        c = c[["event_id", "event_time", "season", "split", "y"]].reset_index(drop=True)
    a = k.loc[c.event_id]
    yv, vm = c.y.to_numpy(float), (c.split == "val").to_numpy()
    assert np.allclose(a.margin.to_numpy(float), yv), "margin mismatch"
    res2 = (yv - a.mu.to_numpy()) ** 2
    const_sd = float(np.sqrt(res2[vm].mean()))
    s2 = float(res2[vm].mean() - a["var"].to_numpy()[vm].mean())
    unc_sd = np.sqrt(s2 + a["var"].to_numpy())
    out = c.copy()
    out["mu__elo_linear"], out["sigma__elo_linear"] = em, es
    out["mu__kalman"], out["sigma__kalman"] = a.mu.to_numpy(), unc_sd
    # post hoc secondary: the Elo baseline has a fitted linear map, so give the Kalman mean one too (val only)
    lin = np.polyfit(a.mu.to_numpy()[vm], yv[vm], 1)
    mu_lin = np.polyval(lin, a.mu.to_numpy())
    out["mu__kalman_linear"] = mu_lin
    out["sigma__kalman_linear"] = float(np.sqrt(np.mean((yv[vm] - mu_lin[vm]) ** 2)))
    save(e_margin, cmeta, sport, f"Kalman margin rating vs Elo margin ({sport.upper()} margin distribution)",
         "continuous", out, "elo_linear", "kalman",
         {"elo_linear": md("walk-forward linear map of tuned Elo difference"),
          "kalman": md("Kalman mean, sd includes rating uncertainty", "medium", pars),
          "kalman_linear": md("val-fitted linear map of the Kalman mean (added after the NFL test result)",
                              params={"slope": round(float(lin[0]), 4), "intercept": round(float(lin[1]), 4)})},
         ["MATH-H03"], 0.05, "statespace", weak + " The Kalman was tuned on win log loss, so its raw margin mean "
         "is overdispersed; kalman_linear was added after seeing the NFL test result and does not set status.")

    unc = c.copy()
    unc["mu__const_sd"], unc["sigma__const_sd"] = a.mu.to_numpy(), const_sd
    unc["mu__rating_uncertainty"], unc["sigma__rating_uncertainty"] = a.mu.to_numpy(), unc_sd
    save(u_exp, cmeta, sport, f"Does rating uncertainty improve {sport.upper()} margin intervals?", "continuous", unc,
         "const_sd", "rating_uncertainty",
         {"const_sd": md("Kalman mean, constant sd from val residuals", params={"sd": round(const_sd, 3)}),
          "rating_uncertainty": md("Kalman mean, sd^2 = s^2 + x'Px", "medium", {"s": round(float(np.sqrt(s2)), 3)})},
         ["MATH-H04"], 0.05, "statespace",
         "Tests only the Kalman posterior variance, not uncertainty in hyperparameters or the lab ridge models.")


if __name__ == "__main__":
    run("nfl", ("MATH-E16", "MATH-E17", "MATH-E20"))
    run("nba", ("MATH-E18", "MATH-E19", "MATH-E21"))
