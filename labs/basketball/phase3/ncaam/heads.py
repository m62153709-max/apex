"""Predictive-distribution heads for the margin and win probability, fitted walk-forward by maximum likelihood.

Given a rating-engine margin signal mu_i (and optional state variance v_i, data-poverty indicators):
  m_i = a + b*mu_i + sum_k c_k z_ik                  (calibrated mean)
  s_i = exp(g0 + sum_j g_j x_ij)                      (heteroscedastic scale; x: gap^2, early, neutral, conf, sqrt(v))
  Y_i = m_i + s_i * eps,  eps ~ Normal | Student-t(nu) | (1-pi_i) N(0,1) + pi_i N(0,kappa^2), pi_i = sigmoid(d0 + d1*|m_i|/10)
P(home win) = P(Y > 0).  Parameters by MLE (L-BFGS) on all eligible completed games of earlier seasons (first 2013).
Discrete margins are scored with the integer-bin probability F(y+.5)-F(y-.5)."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, ndtr, stdtr


def _nlp(z):
    return -0.5 * z * z - 0.9189385332046727


class norm:
    cdf = staticmethod(ndtr)
    logpdf = staticmethod(_nlp)


class tdist:
    cdf = staticmethod(lambda z, nu: stdtr(nu, z))

    @staticmethod
    def logpdf(z, nu):
        return gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - (nu + 1) / 2 * np.log1p(z * z / nu)

LEVELS = np.round(np.arange(0.025, 0.9751, 0.025), 4)
HET = ["gap", "early", "neutral", "conf", "sv"]


def _x(d, het):
    cols = []
    for h in het:
        if h == "gap":
            cols.append((d.mu.to_numpy(float) / 10) ** 2 - 1)
        elif h == "early":
            cols.append(1 / (1 + np.minimum(d.gp_h.to_numpy(float), d.gp_a.to_numpy(float))) - 0.1)
        elif h == "neutral":
            cols.append(d.neutral_i.to_numpy(float) - 0.1)
        elif h == "conf":
            cols.append(d.conf.to_numpy(float) - 0.5)
        elif h == "sv":
            cols.append(np.sqrt(np.maximum(d.v.to_numpy(float), 0)) / 3 - 1)
    return np.column_stack(cols) if cols else np.zeros((len(d), 0))


class Head:
    def __init__(self, family="gauss", het=(), mean_extra=(), mix_gap=True):
        self.family, self.het, self.mean_extra, self.mix_gap = family, list(het), list(mean_extra), mix_gap
        self.theta = None

    def _split(self, th, nx, nz):
        a, b = th[0], th[1]
        c = th[2:2 + nz]
        g0 = th[2 + nz]
        g = th[3 + nz:3 + nz + nx]
        extra = th[3 + nz + nx:]
        return a, b, c, g0, g, extra

    def _mean_scale(self, th, d, X, Z):
        a, b, c, g0, g, extra = self._split(th, X.shape[1], Z.shape[1])
        m = a + b * d.mu.to_numpy(float) + (Z @ c if Z.shape[1] else 0)
        s = np.exp(np.clip(g0 + (X @ g if X.shape[1] else 0), -3, 5))
        return m, s, extra

    def cdf(self, x, m, s, extra):
        z = (x - m) / s
        if self.family == "gauss":
            return norm.cdf(z)
        if self.family == "t":
            nu = 1.5 + np.exp(extra[0])
            return tdist.cdf(z, nu)
        kappa = 1 + np.exp(extra[0])
        pi = expit(extra[1] + extra[2] * np.abs(m) / 10)
        return (1 - pi) * norm.cdf(z) + pi * norm.cdf(z / kappa)

    def logpdf(self, y, m, s, extra):
        z = (y - m) / s
        if self.family == "gauss":
            return norm.logpdf(z) - np.log(s)
        if self.family == "t":
            nu = 1.5 + np.exp(extra[0])
            return tdist.logpdf(z, nu) - np.log(s)
        kappa = 1 + np.exp(extra[0])
        pi = expit(extra[1] + extra[2] * np.abs(m) / 10)
        a = np.log1p(-pi) + norm.logpdf(z)
        b = np.log(pi) + norm.logpdf(z / kappa) - np.log(kappa)
        return np.logaddexp(a, b) - np.log(s)

    def _n_extra(self):
        return {"gauss": 0, "t": 1, "mix": 3}[self.family]

    def fit(self, d, warm=None):
        X, Z = _x(d, self.het), (d[self.mean_extra].to_numpy(float) - 0.0) if self.mean_extra else np.zeros((len(d), 0))
        y = d.margin.to_numpy(float)
        ne = self._n_extra()
        th0 = np.zeros(2 + Z.shape[1] + 1 + X.shape[1] + ne)
        th0[1] = 1.0
        th0[2 + Z.shape[1]] = np.log(11.0)
        if self.family == "t":
            th0[-1] = np.log(5.0)
        if self.family == "mix":
            th0[-3:] = [np.log(1.5), -1.5, 0.0]
        if warm is not None and len(warm) == len(th0):
            th0 = warm.copy()

        def nll(th):
            m, s, ex = self._mean_scale(th, d, X, Z)
            return -np.mean(self.logpdf(y, m, s, ex)) + 1e-4 * np.sum(th[2 + Z.shape[1] + 1:] ** 2)

        r = minimize(nll, th0, method="L-BFGS-B", options={"maxiter": 200, "maxfun": 4000, "ftol": 1e-9})
        self.theta = r.x
        return self

    def predict(self, d):
        X = _x(d, self.het)
        Z = d[self.mean_extra].to_numpy(float) if self.mean_extra else np.zeros((len(d), 0))
        m, s, ex = self._mean_scale(self.theta, d, X, Z)
        p = 1 - self.cdf(0.0, m, s, ex)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        grid = np.linspace(-90, 90, 361)
        # CRPS by integration of (F - 1{x>=y})^2 and quantiles by interpolation of the cdf
        F = np.stack([self.cdf(x, m, s, ex) for x in grid], axis=1)
        y = d.margin.to_numpy(float)
        ind = (grid[None, :] >= y[:, None]).astype(float)
        crps = np.sum((F - ind) ** 2, axis=1) * (grid[1] - grid[0])
        logs = -np.log(np.clip(self.cdf(y + 0.5, m, s, ex) - self.cdf(y - 0.5, m, s, ex), 1e-12, 1))
        q = np.stack([np.interp(LEVELS, F[i], grid) for i in range(len(d))])
        return dict(p=p, crps=crps, logs=logs, q=q, m=m, s=s)


def walk_forward(d, make_head, seasons, first_train=2013):
    """d: eligible completed games with columns mu, v?, gp_h, gp_a, neutral_i, conf, margin, season. Returns frame
    aligned to d rows with season in `seasons`."""
    res = []
    warm = None
    for s in seasons:
        tr, te = d[(d.season >= first_train) & (d.season < s)], d[d.season == s]
        if te.empty:
            continue
        h = make_head().fit(tr, warm)
        warm = h.theta
        o = h.predict(te)
        res.append(pd.DataFrame({"gid": te.gid.values, "p": o["p"], "crps": o["crps"], "logs": o["logs"],
                                 "m": o["m"], "s": o["s"]}, index=te.index).join(
            pd.DataFrame(o["q"], index=te.index, columns=[f"q{i}" for i in range(len(LEVELS))])))
    return pd.concat(res)
