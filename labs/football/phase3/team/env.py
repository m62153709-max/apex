"""Stage-2 residual models on top of the state-space means: game environment (E37) and personnel (E38).

Residual targets r_m = margin - mm, r_t = total - mt (pre-game state-space means, one step ahead).
Environment features (all known pre-game, except that temp/wind are OBSERVED game-day values: forecast data for
history do not exist in the repo, so this is an upper bound on a forecast-based gain):
  margin: rest difference (clip +-7), away travel km/1000, timezone gap, divisional
  total : dome, wind (outdoors), cold (<40F), hot (>85F), wind>15, both-teams-short-rest, divisional, temp (outdoors)
Hierarchy: a home-team random effect on the total (stadium/climate), penalised separately from the fixed
environment effects; penalties chosen by walk-forward grouped CV on seasons strictly before the target season.
Estimation: ridge (= Gaussian MAP with independent normal priors; group penalties are the prior precisions).
"""
import numpy as np
import pandas as pd

from labs.football import features as F

DOME = {"dome", "closed"}


def env_frame(g):
    d = pd.DataFrame({"game_id": g.game_id.values})
    roof = g.roof.fillna("closed")
    dome = roof.isin(DOME).astype(float).values
    temp = np.where(dome == 1, 70.0, g.temp.fillna(60.0).values)
    wind = np.where(dome == 1, 0.0, g.wind.fillna(8.0).values)
    d["dome"], d["wind"], d["cold"], d["hot"] = dome, wind, (temp < 40).astype(float), (temp > 85).astype(float)
    d["gust"] = (wind > 15).astype(float)
    d["temp_out"] = np.where(dome == 1, 0.0, (temp - 60.0) / 20.0)
    d["rest_d"] = (g.home_rest - g.away_rest).clip(-7, 7).astype(float).values
    d["short_both"] = ((g.home_rest < 6) & (g.away_rest < 6)).astype(float).values
    d["div"] = g.div_game.fillna(0).astype(float).values
    trav, tz = [], []
    for x in g.itertuples():
        h, a = F.city(x.home_team, x.season), F.city(x.away_team, x.season)
        trav.append(0.0 if x.neutral else F.km(h, a) / 1000)
        tz.append(0.0 if x.neutral else float(abs(h[2] - a[2])))
    d["travel"], d["tz"] = trav, tz
    d["wind_out"] = d.wind / 10.0
    d["dome_x_cold_vis"] = 0.0
    return d


MARGIN_FIXED = ["rest_d", "travel", "tz"]
TOTAL_FIXED = ["dome", "wind_out", "cold", "hot", "gust", "temp_out", "short_both", "div"]


def team_onehot(g, teams):
    T = np.zeros((len(g), len(teams)))
    ix = {t: i for i, t in enumerate(teams)}
    for r, t in enumerate(g.home_team.values):
        T[r, ix[t]] = 1.0
    return T


def ridge_fit(X, y, pen):
    """pen: per-column penalty vector; intercept unpenalised (column 0)."""
    A = X.T @ X + np.diag(pen)
    return np.linalg.solve(A, X.T @ y)


def walk_forward(resid, Xfixed, Xteam, seasons, play, pen_fixed, pen_team, first=2008):
    """Predict residual for each season s from a ridge fit on seasons [first, s-1] played games."""
    n = len(resid)
    out = np.zeros(n)
    X = np.column_stack([np.ones(n), Xfixed, Xteam])
    pen = np.concatenate([[0.0], np.full(Xfixed.shape[1], pen_fixed), np.full(Xteam.shape[1], pen_team)])
    for s in np.unique(seasons[seasons >= first + 1]):
        tr = play & (seasons < s) & (seasons >= first)
        te = seasons == s
        b = ridge_fit(X[tr], resid[tr], pen)
        out[te] = X[te] @ b
    return out


def choose_penalties(resid, Xfixed, Xteam, seasons, play, grid_f, grid_t, val_seasons, first=2008):
    """Pick (pen_fixed, pen_team) minimising walk-forward squared error on val_seasons (selection data)."""
    best = (np.inf, None)
    for pf in grid_f:
        for pt in grid_t:
            pred = walk_forward(resid, Xfixed, Xteam, seasons, play, pf, pt, first)
            m = play & np.isin(seasons, val_seasons)
            e = float(np.mean((resid[m] - pred[m]) ** 2))
            if e < best[0]:
                best = (e, (pf, pt))
    return best
