"""Phase III bb_perf core: structured count models of per-minute production.

Observation model (conditional on playing m minutes):  y ~ NB(mean = m * f * lam, dispersion phi_i)
  lam      latent per-minute ability, Gamma(S1, S2) filtered sequentially (Gamma-Poisson local level with
           discount delta, off-season discount delta_off, persistent pooling nu to a role-level mean).
  f        multiplicative context factor exp(x'beta): opponent allowance, pace, environment, home, rest,
           usage redistribution r^rho.
  makes    Beta-Binomial(attempts; filtered Beta state) for FT, 2P, 3P.
All filters are the same recursion on (S1, S2): mean S1/S2; update S1+=y, S2+=e; then
  S1 <- d*S1 + (1-d)*nu*mu_g ;  S2 <- d*S2 + (1-d)*nu   (mu_g role-level group mean)
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, expit, logit, betaln
from sklearn.linear_model import PoissonRegressor

from labs.basketball.phase2 import research as R, models as M
from labs.basketball.phase2.data import OUT as P2OUT

P3 = P2OUT.parent.parent / "basketball_p3" / "perf"
STATS = ["pts", "reb", "ast", "fg3a", "fg3m"]
TIERS = [0, 14, 22, 29, 99]


def load():
    f = R.frame_at(1)
    sh = pd.read_parquet(P3 / "shots.parquet").drop_duplicates(["game_id", "athlete_id"])
    f = f.merge(sh.drop(columns=["fg3a", "fg3m"]), on=["game_id", "athlete_id"], how="left")
    for c in ["field_goals_attempted", "field_goals_made", "free_throws_attempted", "free_throws_made", "turnovers"]:
        f[c] = f[c].fillna(0.0)
    f["fta"], f["ftm"] = f.free_throws_attempted, f.free_throws_made
    f["a2"] = (f.field_goals_attempted - f.fg3a).clip(lower=0)
    f["m2"] = np.minimum((f.field_goals_made - f.fg3m).clip(lower=0), f.a2)
    f["ftm"] = np.minimum(f.ftm, f.fta)
    f["tier"] = np.digitize(f.em2.to_numpy(float), TIERS[1:-1])
    f["grp"] = (f.pos.to_numpy(int) * 4 + f.tier).astype(int)
    # usage weights for the redistribution structure (shares sum to one)
    u = (f.S3_use / (f.S3_min + 1e-9)).clip(0.02, 1.2)
    f["w_use"] = f.em1.clip(lower=0) * u
    f = f.sort_values(["athlete_id", "tip", "game_id"], kind="stable").reset_index(drop=True)
    f["usage_r"] = usage_ratio(f)
    return f


def usage_ratio(f):
    """r_i = (w_i + sum_{j!=i} w_j) / (w_i + sum_{j!=i} q_j w_j): inverse of the team's available usage share."""
    q = f.q_prior.to_numpy(float)
    w = f.w_use.to_numpy(float)
    key = f.game_id.astype("int64") * 100000 + f.team_id.astype("int64")
    tot = pd.Series(w).groupby(key.to_numpy()).transform("sum").to_numpy()
    av = pd.Series(w * q).groupby(key.to_numpy()).transform("sum").to_numpy()
    return (tot / np.clip(av - w * q + w, 1e-6, None)).astype(np.float32)


class Struct:
    """Padded chronological structure per player for the vectorised filter."""

    def __init__(self, f):
        pid = f.athlete_id.to_numpy()
        n = len(f)
        change = np.r_[True, pid[1:] != pid[:-1]]
        self.pcode = np.cumsum(change) - 1
        start = np.flatnonzero(change)
        self.k = np.arange(n) - start[self.pcode]
        self.P = len(start)
        self.L = int(self.k.max()) + 1
        order = np.argsort(self.k, kind="stable")
        counts = np.bincount(self.k, minlength=self.L)
        offs = np.r_[0, np.cumsum(counts)]
        self.steps = [order[offs[i]:offs[i + 1]] for i in range(self.L)]   # rows at step k
        self.season = f.season.to_numpy()
        self.played = (f.played.to_numpy() == 1)
        self.grp = f.grp.to_numpy()
        # season change flag relative to the player's previous row
        prev_season = np.r_[-1, self.season[:-1]]
        self.newseason = (~change) & (self.season != prev_season)


def run_filter(st, y, e, mu_g, d, d_off, nu, c0):
    """Returns (S1, S2) before each row. y, e per row (e = exposure, y/e the observed rate). mu_g per row."""
    n = len(y)
    S1p, S2p = np.zeros(n), np.zeros(n)
    c1, c2 = np.zeros(st.P), np.zeros(st.P)
    pl = st.played
    for k, rows in enumerate(st.steps):
        p = st.pcode[rows]
        if k == 0:
            a, b = c0 * mu_g[rows], np.full(len(rows), c0)
        else:
            a, b = c1[p], c2[p]
            ns = st.newseason[rows]
            if ns.any():
                a = np.where(ns, d_off * a, a)
                b = np.where(ns, d_off * b, b)
        S1p[rows], S2p[rows] = a, b
        up = pl[rows]
        a = np.where(up, a + y[rows], a)
        b = np.where(up, b + e[rows], b)
        a2 = np.where(up, d * a + (1 - d) * nu * mu_g[rows], a)
        b2 = np.where(up, d * b + (1 - d) * nu, b)
        c1[p], c2[p] = a2, b2
    return S1p, S2p


def nb_ll(y, mu, phi):
    mu = np.clip(mu, 1e-6, None)
    r = 1.0 / np.clip(phi, 1e-4, None)
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))


def bb_ll(k, a, al, be):
    return (gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1) + betaln(k + al, a - k + be) - betaln(al, be))


def group_mean(num, den, grp, mask, ngrp=12):
    s = np.bincount(grp[mask], weights=num[mask], minlength=ngrp)
    t = np.bincount(grp[mask], weights=den[mask], minlength=ngrp)
    return s / np.clip(t, 1e-9, None)


def moment_phi(y, mu, grp, mask, ngrp=12):
    """MoM overdispersion per group: sum((y-mu)^2-mu)/sum(mu^2), floored."""
    num = np.bincount(grp[mask], weights=((y - mu) ** 2 - mu)[mask], minlength=ngrp)
    den = np.bincount(grp[mask], weights=(mu ** 2)[mask], minlength=ngrp)
    return np.clip(num / np.clip(den, 1e-9, None), 0.003, 3.0)


def phi_track(st, y, mu, phi_g, mu2_g, n0, dphi):
    """Player-specific dispersion: shrunk discounted MoM. Returns phi per row (state before the row)."""
    n = len(y)
    out = np.zeros(n)
    cn, cd = np.zeros(st.P), np.zeros(st.P)
    pl = st.played
    w = mu ** 2 / mu2_g
    ex = ((y - mu) ** 2 - mu) / mu2_g
    for k, rows in enumerate(st.steps):
        p = st.pcode[rows]
        num, den = cn[p], cd[p]
        out[rows] = (num + n0 * phi_g[st.grp[rows]]) / (den + n0)
        up = pl[rows]
        cn[p] = np.where(up, dphi * num + ex[rows], num)
        cd[p] = np.where(up, dphi * den + w[rows], den)
    return np.clip(out, 0.003, 3.0)


# ------------------------------------------------------------------ context adjustment (multiplicative factor f)
def design(f, stat, cfg):
    stat = {"fta": "pts", "a2": "pts"}.get(stat, stat)
    cols = [f.home.to_numpy(float), (f.rest.to_numpy(float) == 0).astype(float), f.playoff.to_numpy(float)]
    if cfg.get("opp", True):
        cols += [np.log(np.clip(f[f"allow_{stat}"].to_numpy(float), 0.3, 3)), np.log(f.opp_pace.to_numpy(float) / 98.0),
                 (f.exp_pts.to_numpy(float) - 110) / 20, np.abs(f.exp_margin.to_numpy(float)) / 10]
    u = cfg.get("usage", "struct")
    if u == "struct":
        cols += [np.log(np.clip(f.usage_r.to_numpy(float), 0.5, 3))]
    elif u == "raw":
        cols += [f[c].to_numpy(float) / 20 for c in ["vac", "newvac", "vac_use", "newvac_use"]]
    return np.column_stack(cols)


def fit_beta(X, y, off, mask):
    """Poisson regression of y on exp(X b) * off."""
    o = np.clip(off[mask], 1e-3, None)
    m = PoissonRegressor(alpha=1e-6, max_iter=300).fit(X[mask], y[mask] / o, sample_weight=o)
    return m


def _unpack(th, cfg, kind):
    d = expit(th[0]) if cfg.get("dyn", True) else 1.0
    doff = expit(th[1]) if cfg.get("dyn", True) else 1.0
    nu = np.exp(th[2]) if cfg.get("pool", True) else 0.0
    c0 = np.exp(th[3]) if cfg.get("pool", True) else cfg.get("c0_nopool", 1.0)
    return d, doff, nu, c0


def fit_gp(f, st, stat, tr, cfg, iters=2):
    """Gamma-Poisson filter + context factor, hyperparameters by training NB log-likelihood.
    tr: boolean mask of training rows (played, in the training window). Returns dict of per-row outputs."""
    y = f[stat].to_numpy(float)
    m = f["min"].to_numpy(float)
    grp = st.grp
    mtr = tr & st.played
    mu_tab = group_mean(y, m, grp, mtr)
    mu_g = mu_tab[grp]
    X = design(f, stat, cfg)
    fac = np.ones(len(f))
    th = np.array([logit(0.985), logit(0.9), np.log(400.0), np.log(150.0)])
    for it in range(iters if cfg.get("opp", True) or cfg.get("usage", "struct") else 1):
        e = m * fac

        def obj(t):
            d, doff, nu, c0 = _unpack(t, cfg, "gp")
            S1, S2 = run_filter(st, y, e, mu_g, d, doff, nu, c0)
            mu = e * S1 / S2
            phi = moment_phi(y, mu, grp, mtr)[grp]
            return -nb_ll(y[mtr], mu[mtr], phi[mtr]).sum() / mtr.sum()

        free = cfg.get("dyn", True) or cfg.get("pool", True)
        if free:
            idx = [0, 1] if cfg.get("dyn", True) else []
            idx += [2, 3] if cfg.get("pool", True) else []

            def obj_sub(z):
                t = th.copy()
                t[idx] = z
                return obj(t)
            r = minimize(obj_sub, th[idx], method="Nelder-Mead", options={"maxiter": cfg.get("maxiter", 90), "xatol": 2e-2, "fatol": 1e-6})
            th[idx] = r.x
        d, doff, nu, c0 = _unpack(th, cfg, "gp")
        S1, S2 = run_filter(st, y, e, mu_g, d, doff, nu, c0)
        lam = S1 / S2
        if cfg.get("opp", True) or cfg.get("usage", "struct"):
            mod = fit_beta(X, y, m * lam, mtr)
            fac = np.clip(mod.predict(X), 0.2, 5.0)
        else:
            mod = None
    e = m * fac
    S1, S2 = run_filter(st, y, e, mu_g, d, doff, nu, c0)
    lam = S1 / S2
    mu = e * lam
    phi_g = moment_phi(y, mu, grp, mtr)
    mu2_g = np.maximum(group_mean(mu ** 2, np.ones(len(mu)), grp, mtr), 1e-6)[grp]
    # player-specific dispersion hyperparameters (n0, delta_phi) by training NB log-likelihood
    if cfg.get("pdisp", True):
        def objp(t):
            ph = phi_track(st, y, mu, phi_g, mu2_g, np.exp(t[0]), expit(t[1]))
            return -nb_ll(y[mtr], mu[mtr], ph[mtr]).sum() / mtr.sum()
        rp = minimize(objp, [np.log(40.0), logit(0.99)], method="Nelder-Mead", options={"maxiter": 40, "xatol": 5e-2})
        n0, dphi = np.exp(rp.x[0]), expit(rp.x[1])
        phi_i = phi_track(st, y, mu, phi_g, mu2_g, n0, dphi)
    else:
        n0, dphi, phi_i = np.nan, np.nan, phi_g[grp]
    return {"lam": lam, "fac": fac, "phi_i": phi_i, "phi_g": phi_g[grp], "S1": S1, "S2": S2,
            "params": {"delta": d, "delta_off": doff, "nu": nu, "c0": c0, "n0": n0, "delta_phi": dphi,
                       "beta": None if mod is None else [float(mod.intercept_)] + list(map(float, mod.coef_)),
                       "mu_group": mu_tab.tolist()}}


def fit_bb(f, st, kcol, acol, tr, cfg):
    """Beta-Binomial make-probability filter. S1 = alpha (successes), S2 = alpha+beta (attempts)."""
    k = f[kcol].to_numpy(float)
    a = f[acol].to_numpy(float)
    grp = st.grp
    mtr = tr & st.played & (a > 0)
    p_tab = group_mean(k, a, grp, mtr)
    p_g = p_tab[grp]
    th = np.array([logit(0.995), logit(0.9), np.log(300.0), np.log(60.0)])

    def run(t):
        d, doff, nu, c0 = _unpack(t, cfg, "bb")
        return run_filter(st, k, a, p_g, d, doff, nu, c0)

    def obj(t):
        S1, S2 = run(t)
        return -bb_ll(k[mtr], a[mtr], S1[mtr], (S2 - S1)[mtr]).sum() / mtr.sum()
    idx = ([0, 1] if cfg.get("dyn", True) else []) + ([2, 3] if cfg.get("pool", True) else [])
    if idx:
        def obj_sub(z):
            t = th.copy()
            t[idx] = z
            return obj(t)
        r = minimize(obj_sub, th[idx], method="Nelder-Mead", options={"maxiter": cfg.get("maxiter", 70), "xatol": 2e-2})
        th[idx] = r.x
    S1, S2 = run(th)
    d, doff, nu, c0 = _unpack(th, cfg, "bb")
    return {"alpha": np.clip(S1, 1e-3, None), "beta": np.clip(S2 - S1, 1e-3, None),
            "params": {"delta": d, "delta_off": doff, "nu": nu, "c0": c0, "p_group": p_tab.tolist()}}
