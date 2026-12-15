"""Conditional minutes distribution given appearance, with team-level conservation.

Notation: i player, g team-game, Y_ig minutes in (0, 60), z = logit(Y/60).
1. Own-role level mu0_i (ridge on Kalman/EW state, workload, rest; no teammate information).
2. Conservation slack b_g solving   sum_j p_j * 60 * sigmoid(logit(mu0_j/60) + b_g) = T     (expected team minutes = T)
   i.e. a team-level multinomial-logit allocation of the T = ~240+OT minutes among players weighted by availability p_j;
   when teammates are out (p_j small) b_g > 0 and minutes flow to the others, saturating near the cap (stars absorb
   less than bench) with no free parameters.
3. Observation model (two-regime logit-normal mixture):
      z | regime 1 ~ N(m_i, s_i^2),   z | regime 2 ~ N(m_i - exp(d), (s_i exp(c))^2)   (limited / foul trouble / early exit)
      m_i = beta . x_i,  log s_i = gamma . x_i^s,  logit pi_i = delta . x_i^pi
   x contains logit(mu0), slack b_g (and its interaction with role), game script |expected margin| and its interaction
   with role (blowouts), workload, status, ramp-up after missed games.
Estimation: penalised maximum likelihood, analytic gradients, L-BFGS. Failure modes: candidate set misses non-listed
newcomers (slack slightly too high); T mis-specified in OT-heavy games."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm

YMAX = 60.0
ROLE = ["kf_m", "em0", "em1", "em2", "em3", "em4", "last_min", "st_ew", "last_st", "miss", "share10"]


def _g(f):
    return (f.game_id.astype("int64") * 100000 + f.team_id.astype("int64") % 100000).to_numpy()


def fit_role(tr, alpha=30.0):
    """mu0: ridge regression of minutes (played rows) on own-history features (no teammate info)."""
    X = role_x(tr)
    y = tr["min"].to_numpy(float)
    A = X.T @ X + alpha * np.eye(X.shape[1]); A[0, 0] -= alpha
    return np.linalg.solve(A, X.T @ y)


def role_x(f):
    b2b = f.b2b.to_numpy(float)
    cols = [np.ones(len(f))] + [f[c].to_numpy(float) for c in ROLE] + [
        np.log1p(f.kf_P.to_numpy(float)), f.w3.to_numpy(float) / 10, f.w7.to_numpy(float) / 10, b2b,
        np.minimum(f.rest.to_numpy(float), 4), f.playoff.to_numpy(float), f.new_team.to_numpy(float),
        np.log1p(np.minimum(f.days_since.to_numpy(float), 60))]
    return np.column_stack(cols)


def mu0(coef, f):
    return np.clip(role_x(f) @ coef, 1.0, 44.0)


def slack(f, m0, p, T):
    """Per team-game b_g with sum_j p_j YMAX sigmoid(logit(m0_j/YMAX) + b) = T (Newton, vectorised)."""
    _, inv = np.unique(_g(f), return_inverse=True)
    a = logit(np.clip(m0 / YMAX, 1e-3, 1 - 1e-3))
    b = np.zeros(inv.max() + 1)
    for _ in range(40):
        s = expit(a + b[inv])
        tot = np.bincount(inv, p * YMAX * s)
        d = np.bincount(inv, p * YMAX * s * (1 - s))
        b = b + np.clip((T - tot) / np.maximum(d, 1e-6), -1.5, 1.5)
    return np.clip(b[inv], -3, 3)


def feats(f, m0, b, flags=("slack", "script", "work")):
    """Return design matrices (mean, scale, mix) for the mixture."""
    a = logit(np.clip(m0 / YMAX, 1e-3, 1 - 1e-3))
    st = f.st_ew.to_numpy(float)
    ab = f.absm.to_numpy(float) / 8
    one = np.ones(len(f))
    kfa = logit(np.clip(f.kf_m.to_numpy(float) / YMAX, 1e-3, 1 - 1e-3))
    S = [f[f"st{i}"].to_numpy(float) for i in (2, 3, 4)]
    miss = np.minimum(f.miss.to_numpy(float), 8) / 4
    xm = [one, a, kfa]
    xm += [S[0], S[1], S[2], miss, miss * st, f.home.to_numpy(float)]
    if "slack" in flags:
        xm += [b, b * st, b * a]
    if "script" in flags:
        xm += [ab, ab * st, ab * a, ab ** 2]
    if "work" in flags:
        xm += [f.b2b.to_numpy(float), f.b2b.to_numpy(float) * st, f.w3.to_numpy(float) / 40, f.w7.to_numpy(float) / 100,
               np.minimum(f.rest.to_numpy(float), 4) / 2, f.playoff.to_numpy(float)]
    xs = [one, st, a, np.log1p(f.kf_P.to_numpy(float)) / 3, miss, S[1], S[2]]
    if "script" in flags:
        xs += [ab, ab * st]
    xp = [one, st, a, miss, S[1], S[2], f.new_team.to_numpy(float)]
    if "script" in flags:
        xp += [ab, ab * st]
    return tuple(np.column_stack(x) for x in (xm, xs, xp))


class Mixture:
    def __init__(self, lam=1e-3, freeze_mix=False):
        self.lam, self.freeze_mix = lam, freeze_mix

    def _unpack(self, th):
        a, b, c = self.k
        return th[:a], th[a:a + b], th[a + b:a + b + c], th[-3:]

    def _core(self, th, Xm, Xs, Xp, z):
        bm, bs, bp, (d, c, _) = self._unpack(th)
        m, ls, lp = Xm @ bm, np.clip(Xs @ bs, -3, 1.5), Xp @ bp
        s = np.exp(ls); pi = expit(lp)
        e = np.exp(d); s2 = s * np.exp(c)
        u1, u2 = (z - m) / s, (z - (m - e)) / s2
        l1 = (1 - pi) * np.exp(-0.5 * u1 ** 2) / s
        l2 = pi * np.exp(-0.5 * u2 ** 2) / s2
        return m, s, pi, e, s2, u1, u2, l1, l2

    def nll(self, th, Xm, Xs, Xp, z):
        *_, l1, l2 = self._core(th, Xm, Xs, Xp, z)
        pen = self.lam * len(z) * 0 + self.lam * (th[:-3] ** 2).sum()
        return -np.log(l1 + l2 + 1e-300).sum() / len(z) + pen

    def grad(self, th, Xm, Xs, Xp, z):
        m, s, pi, e, s2, u1, u2, l1, l2 = self._core(th, Xm, Xs, Xp, z)
        tot = l1 + l2 + 1e-300
        r2 = l2 / tot; r1 = 1 - r2
        n = len(z)
        dm = r1 * u1 / s + r2 * u2 / s2
        dls = r1 * (u1 ** 2 - 1) + r2 * (u2 ** 2 - 1)
        dlp = r2 - pi
        dd = (r2 * u2 / s2 * (-e)).sum() * -1 * -1  # d logL / d d = dL/dm2 * (-e), dm2 = u2/s2
        dd = (r2 * (u2 / s2) * (-e)).sum()
        dc = (r2 * (u2 ** 2 - 1)).sum()
        gm, gs, gp = Xm.T @ dm, Xs.T @ dls, Xp.T @ dlp
        g = np.concatenate([gm, gs, gp, [dd, dc, 0.0]]) / n
        g = -g
        g[:-3] += 2 * self.lam * th[:-3]
        return g

    def fit(self, Xm, Xs, Xp, y):
        z = logit(np.clip(y, 0.5, 59.5) / YMAX)
        self.k = (Xm.shape[1], Xs.shape[1], Xp.shape[1])
        th0 = np.zeros(sum(self.k) + 3)
        th0[0] = 0.0; th0[self.k[0]] = np.log(0.7); th0[self.k[0] + self.k[1]] = -2.0
        th0[-3:] = [np.log(1.0), 0.3, 0.0]
        self.mean_scale = (Xm, )
        bounds = [(None, None)] * len(th0)
        if self.freeze_mix:
            th0[self.k[0] + self.k[1]] = -15.0
            for j in range(self.k[0] + self.k[1], len(th0) - 3):
                bounds[j] = (-15.0, -15.0) if j == self.k[0] + self.k[1] else (0.0, 0.0)
            th0[self.k[0] + self.k[1] + 1:len(th0) - 3] = 0.0
        r = minimize(self.nll, th0, args=(Xm, Xs, Xp, z), jac=self.grad, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 500})
        self.th, self.fun, self.ok = r.x, r.fun, r.success
        return self

    def cdf_grid(self, Xm, Xs, Xp, grid):
        bm, bs, bp, (d, c, _) = self._unpack(self.th)
        m, s, pi = Xm @ bm, np.exp(np.clip(Xs @ bs, -3, 1.5)), expit(Xp @ bp)
        zg = logit(np.clip(grid, 0.25, 59.75) / YMAX)[None, :]
        e = np.exp(d); s2 = s * np.exp(c)
        F = (1 - pi)[:, None] * norm.cdf((zg - m[:, None]) / s[:, None]) + \
            pi[:, None] * norm.cdf((zg - (m - e)[:, None]) / s2[:, None])
        return F

    def nll_rows(self, Xm, Xs, Xp, y):
        z = logit(np.clip(y, 0.5, 59.5) / YMAX)
        *_, l1, l2 = self._core(self.th, Xm, Xs, Xp, z)
        return -np.log(l1 + l2 + 1e-300)


GRID = np.arange(0.5, 60.0, 0.5)


def cond_quantiles(F, levels, grid=GRID):
    """Quantiles of a conditional CDF on the grid by linear interpolation; F (n, len(grid)). Support floor 0."""
    out = np.zeros((len(F), len(levels)))
    Fe = np.concatenate([np.zeros((len(F), 1)), F, np.ones((len(F), 1))], axis=1)
    ge = np.concatenate([[0.0], grid, [60.0]])
    for i, u in enumerate(levels):
        idx = (Fe < u[:, None] if np.ndim(u) else Fe < u).sum(axis=1).clip(1, len(ge) - 1)
        lo, hi = Fe[np.arange(len(F)), idx - 1], Fe[np.arange(len(F)), idx]
        w = np.where(hi > lo, (u - lo) / np.maximum(hi - lo, 1e-12), 0.0)
        out[:, i] = ge[idx - 1] + w * (ge[idx] - ge[idx - 1])
    return out


def uncond_quantiles(F, p, levels):
    """Unconditional quantiles with the atom 1-p at 0: tau <= 1-p -> 0, else conditional level (tau-(1-p))/p."""
    out = np.zeros((len(F), len(levels)))
    for k, tau in enumerate(levels):
        u = np.clip((tau - (1 - p)) / np.maximum(p, 1e-9), 0, 1)
        q = cond_quantiles(F, [u])[:, 0]
        out[:, k] = np.where(tau <= 1 - p, 0.0, q)
    return out
