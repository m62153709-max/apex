"""Minutes: model fitting and scoring helpers (conditional CDF on a grid -> quantiles / CRPS / PIT / coverage)."""
import numpy as np
import pandas as pd
from apex.metrics import quantile_crps_each
from labs.basketball.phase3.minutes import minutes as MN

LEVELS9 = [.025, .05, .1, .25, .5, .75, .9, .95, .975]
LEVELS39 = list(np.round(np.arange(1, 40) / 40, 4))
VACF = ["vac", "newvac", "vac_use", "newvac_use", "pos_newvac", "team_qmin", "rank", "opp_vac", "opp_newvac"]


def team_total(tr):
    return float(tr.groupby(["game_id", "team_id"])["min"].sum().mean())


def run_mixture(f, p, tr, te, flags=("slack", "script", "work"), lam=1e-3, freeze_mix=False, hetero=True, vacfeat=False,
                role_alpha=30.0):
    """tr/te boolean masks over f; p: availability probabilities for ALL rows of f. Returns CDF grid for rows te."""
    pl = tr & (f.played.to_numpy() == 1)
    coef = MN.fit_role(f[pl], role_alpha)
    m0 = MN.mu0(coef, f)
    T = team_total(f[tr])
    b = MN.slack(f, m0, p, T) if "slack" in flags else np.zeros(len(f))
    Xm, Xs, Xp = MN.feats(f, m0, b, flags)
    if vacfeat:
        Z = f[VACF].to_numpy(float); Z = Z / np.maximum(np.abs(Z[tr.nonzero()[0] if hasattr(tr, 'nonzero') else tr]).mean(0), 1e-6) if False else Z / 100.0
        Xm = np.column_stack([Xm, Z])
    if not hetero:
        Xs = Xs[:, :1]
    mdl = MN.Mixture(lam, freeze_mix).fit(Xm[pl], Xs[pl], Xp[pl], f["min"].to_numpy(float)[pl])
    F = mdl.cdf_grid(Xm[te], Xs[te], Xp[te], MN.GRID)
    return F, mdl


def run_baseline(f, tr, te, start=2020, bins=12, alpha=10.0, absence=True, season_col="season"):
    """Strong simple model: tuned ridge on EW/Kalman minutes + rest + (teammate absence + status) ; empirical residual
    quantiles in bins of the projection (same distribution layer as Phase II)."""
    cols = ["em0", "em1", "em2", "em3", "em4", "last_min", "st_ew", "last_st", "miss", "share10", "kf_m", "rest", "b2b",
            "w3", "w7", "playoff", "new_team", "home", "absm"]
    if absence:
        cols += VACF + ["st1", "st2", "st3", "st4", "st5", "submitted"]
    pl = tr & (f.played.to_numpy() == 1) & (f.season.to_numpy() >= start)
    X = np.column_stack([np.ones(len(f)), f[cols].to_numpy(float)])
    mu, sd = X[pl].mean(0), X[pl].std(0) + 1e-9
    mu[0], sd[0] = 0, 1
    Xs_ = (X - mu) / sd
    y = f["min"].to_numpy(float)
    A = Xs_[pl].T @ Xs_[pl] + alpha * np.eye(X.shape[1]); A[0, 0] -= alpha
    w = np.linalg.solve(A, Xs_[pl].T @ y[pl])
    m = np.clip(Xs_ @ w, 1, 44)
    edges = np.quantile(m[pl], np.linspace(0, 1, bins + 1))[1:-1]
    lv = (np.arange(31) + .5) / 31
    resid = (y - m)
    q = np.stack([np.quantile(resid[pl][np.digitize(m[pl], edges) == i], lv) for i in range(bins)])
    nodes = np.clip(m[te][:, None] + q[np.digitize(m[te], edges)], 0.5, 58)
    nodes = np.sort(nodes, axis=1)
    G = MN.GRID
    F = np.stack([np.interp(G, row, lv, left=0.0, right=1.0) for row in nodes])
    return F, m[te]


def scores(y, p, F, levels=LEVELS9, played=None):
    """Unconditional quantile CRPS (corrected level weights), coverage 80, mean pinball; plus conditional rows."""
    q = MN.uncond_quantiles(F, p, levels)
    c = quantile_crps_each(y, q, levels)
    lo, hi = MN.uncond_quantiles(F, p, [0.1, 0.9]).T
    return c, ((y >= lo) & (y <= hi)), q


def cond_scores(y, F, levels=LEVELS9):
    q = MN.cond_quantiles(F, [np.full(len(F), l) for l in levels])
    c = quantile_crps_each(y, q, levels)
    lo, hi = MN.cond_quantiles(F, [np.full(len(F), 0.1), np.full(len(F), 0.9)]).T
    return c, ((y >= lo) & (y <= hi))


def pit(y, F, rng):
    """Randomised PIT for integer minutes: u ~ U(F(y-0.5), F(y+0.5)) on the conditional CDF."""
    G = MN.GRID
    idx = lambda v: np.clip(np.searchsorted(G, v), 0, len(G) - 1)
    lo = F[np.arange(len(F)), idx(np.maximum(y - 0.5, 0.5))] * (y > 0.5)
    hi = F[np.arange(len(F)), idx(y + 0.5)]
    return lo + rng.random(len(y)) * np.maximum(hi - lo, 0)
