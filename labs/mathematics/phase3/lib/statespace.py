"""State-space tools.

1. Local level model  y_t = mu_t + e_t,  e~N(0,r);  mu_t = mu_{t-1} + w_t,  w~N(0,q).
   Kalman filter with diffuse-ish prior N(m0,p0); exact Gaussian log-likelihood by prediction-error decomposition;
   MLE of (q, r) (L-BFGS on logs) and EM (RTS smoother, closed-form M step). Identifiable when t >> 1.

2. Multi-team rating filters. Latent rating h_k of team/player k follows a random walk per game played:
       h_k <- h_k + w,  w ~ N(0, q)                      (drift variance q per game appearance)
       at the first game of a new season  h_k <- rho h_k,  P_k <- rho^2 P_k + tau   (offseason regression/jump)
       unseen team: h=0, P=p0                                                       (prior; hierarchical pooling)
   Observation, game g with sides i (home/first) and j:
       Gaussian:  y = h_i - h_j + hfa*home + e,  e ~ N(0, r)                (margins)
       Logistic:  P(y=1) = sigmoid(h_i - h_j + hfa*home)                    (wins; extended-Kalman / assumed density)
   Posterior kept as a diagonal (per-team variance) assumed-density filter; `full_cov=True` keeps the exact joint
   covariance for the Gaussian model (used for ablation). Parameters are estimated by maximising the exact
   one-step predictive (marginal) likelihood on an estimation window, i.e. an empirical-Bayes fit (type-II ML).
   q=0 gives a static-within-season model (hierarchical pooled ratings); Elo is the fixed-gain special case.
Cost: O(G) per pass for the diagonal filter (about 6 microseconds per game in CPython), O(G n^2) for full cov.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

# ---------------------------------------------------------------- local level
def local_level_filter(y, q, r, m0=0.0, p0=1e6):
    """Returns filtered mean, filtered var, one-step predictive mean/var and the log-likelihood."""
    y = np.asarray(y, float)
    n = len(y)
    m, p = m0, p0
    fm, fp, pm, pv = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    ll = 0.0
    for t in range(n):
        pp = p + (q if t > 0 else 0.0)
        s = pp + r
        e = y[t] - m
        pm[t], pv[t] = m, s
        ll += -0.5 * (math.log(2 * math.pi * s) + e * e / s)
        k = pp / s
        m = m + k * e
        p = (1 - k) * pp
        fm[t], fp[t] = m, p
    return fm, fp, pm, pv, ll


def local_level_mle(y, m0=None, p0=None):
    y = np.asarray(y, float)
    v = float(np.var(np.diff(y))) / 2 + 1e-9 if len(y) > 2 else 1.0
    m0 = float(y[0]) if m0 is None else m0
    p0 = float(np.var(y) + 1) if p0 is None else p0
    f = lambda th: -local_level_filter(y, math.exp(th[0]), math.exp(th[1]), m0, p0)[-1]
    best = None
    for a in (-2.0, 0.0, 2.0):                     # three starts on log(q/v)
        res = minimize(f, [math.log(v) + a, math.log(v)], method="L-BFGS-B",
                       bounds=[(-25, 25), (-25, 25)])
        if best is None or res.fun < best.fun:
            best = res
    return {"q": math.exp(best.x[0]), "r": math.exp(best.x[1]), "loglik": -best.fun}


def local_level_em(y, q0=1.0, r0=1.0, iters=300, tol=1e-9, m0=None, p0=None):
    """EM for (q,r) with the Rauch-Tung-Striebel smoother (Shumway-Stoffer). Log-likelihood is non-decreasing."""
    y = np.asarray(y, float)
    n = len(y)
    m0 = float(y[0]) if m0 is None else m0
    p0 = float(np.var(y) + 1) if p0 is None else p0
    q, r = q0, r0
    lls = []
    for _ in range(iters):
        fm, fp, _, _, ll = local_level_filter(y, q, r, m0, p0)
        lls.append(ll)
        sm, sp = fm.copy(), fp.copy()
        J = np.zeros(n)
        for t in range(n - 2, -1, -1):
            pp = fp[t] + q
            J[t] = fp[t] / pp
            sm[t] = fm[t] + J[t] * (sm[t + 1] - fm[t])
            sp[t] = fp[t] + J[t] ** 2 * (sp[t + 1] - pp)
        # lag-one covariance P_{t,t-1|n} = J_{t-1} P_{t|n}
        lag = J[:-1] * sp[1:]
        dif = sp[1:] + sp[:-1] - 2 * lag + (sm[1:] - sm[:-1]) ** 2
        q_new = float(dif.mean())
        r_new = float(np.mean((y - sm) ** 2 + sp))
        if abs(ll - lls[-2]) < tol if len(lls) > 1 else False:
            break
        q, r = max(q_new, 1e-12), max(r_new, 1e-12)
    return {"q": q, "r": r, "loglik": lls[-1], "loglik_path": lls}


# ---------------------------------------------------------------- team rating filters
@dataclass
class Params:
    q: float = 0.0        # drift variance per game appearance
    r: float = 1.0        # observation variance (Gaussian) ; ignored for logistic
    hfa: float = 0.0
    rho: float = 1.0      # offseason shrink
    tau: float = 0.0      # offseason added variance
    p0: float = 1.0       # prior variance of an unseen team

    def as_dict(self):
        return dict(self.__dict__)


def _season_roll(h, P, last, k, s, prm):
    if last[k] < 0:
        h[k], P[k] = 0.0, prm.p0
    elif last[k] != s:
        h[k] = prm.rho * h[k]
        P[k] = prm.rho ** 2 * P[k] + prm.tau
    else:
        P[k] += prm.q
    last[k] = s


def run_gaussian(i, j, y, home, season, n_teams, prm: Params, full_cov=False, return_state=False):
    """Sequential predict/update pass. Returns predictive mean and variance per game (before seeing y)."""
    G = len(y)
    i, j, season = np.asarray(i), np.asarray(j), np.asarray(season)
    y, home = np.asarray(y, float), np.asarray(home, float)
    mean, var = np.empty(G), np.empty(G)
    h = [0.0] * n_teams
    last = [-1] * n_teams
    if full_cov:
        return _run_gaussian_full(i, j, y, home, season, n_teams, prm)
    P = [prm.p0] * n_teams
    for g in range(G):
        a, b, s = int(i[g]), int(j[g]), int(season[g])
        _season_roll(h, P, last, a, s, prm)
        _season_roll(h, P, last, b, s, prm)
        m = h[a] - h[b] + prm.hfa * home[g]
        S = P[a] + P[b] + prm.r
        mean[g], var[g] = m, S
        e = y[g] - m
        ka, kb = P[a] / S, P[b] / S
        h[a] += ka * e
        h[b] -= kb * e
        P[a] -= P[a] * ka
        P[b] -= P[b] * kb
    if return_state:
        return mean, var, {"h": np.array(h), "P": np.array(P), "last": np.array(last)}
    return mean, var


def _run_gaussian_full(i, j, y, home, season, n, prm):
    G = len(y)
    h = np.zeros(n)
    C = np.zeros((n, n))
    last = np.full(n, -1)
    mean, var = np.empty(G), np.empty(G)
    for g in range(G):
        for k in (int(i[g]), int(j[g])):
            s = int(season[g])
            if last[k] < 0:
                h[k] = 0.0
                C[k, :] = 0
                C[:, k] = 0
                C[k, k] = prm.p0
            elif last[k] != s:
                h[k] *= prm.rho
                C[k, :] *= prm.rho
                C[:, k] *= prm.rho
                C[k, k] += prm.tau
            else:
                C[k, k] += prm.q
            last[k] = s
        a, b = int(i[g]), int(j[g])
        m = h[a] - h[b] + prm.hfa * home[g]
        v = C[a, a] + C[b, b] - 2 * C[a, b]
        S = v + prm.r
        mean[g], var[g] = m, S
        c = C[:, a] - C[:, b]
        K = c / S
        h += K * (y[g] - m)
        C -= np.outer(c, c) / S
    return mean, var


def run_logistic(i, j, y, home, season, n_teams, prm: Params, return_state=False):
    """Win/loss observations. Predictive probability integrates the state variance (probit-style moment match);
    `plug` returns sigmoid(mean) as well. y in {0,1} for side i. Returns (p_pred, p_plug, V)."""
    G = len(y)
    i, j, season = np.asarray(i), np.asarray(j), np.asarray(season)
    y, home = np.asarray(y, float), np.asarray(home, float)
    p_pred, p_plug, Vv = np.empty(G), np.empty(G), np.empty(G)
    h = [0.0] * n_teams
    last = [-1] * n_teams
    P = [prm.p0] * n_teams
    c = math.pi / 8
    for g in range(G):
        a, b, s = int(i[g]), int(j[g]), int(season[g])
        _season_roll(h, P, last, a, s, prm)
        _season_roll(h, P, last, b, s, prm)
        d = h[a] - h[b] + prm.hfa * home[g]
        V = P[a] + P[b]
        p = 1.0 / (1.0 + math.exp(-d / math.sqrt(1 + c * V)))
        p_pred[g], p_plug[g], Vv[g] = p, 1.0 / (1.0 + math.exp(-d)), V
        w = max(p * (1 - p), 1e-6)
        S = V + 1.0 / w
        e = (y[g] - p) / w
        ka, kb = P[a] / S, P[b] / S
        h[a] += ka * e
        h[b] -= kb * e
        P[a] -= P[a] * ka
        P[b] -= P[b] * kb
    if return_state:
        return p_pred, p_plug, Vv, {"h": np.array(h), "P": np.array(P), "last": np.array(last)}
    return p_pred, p_plug, Vv


def run_elo(i, j, y, home, season, n_teams, K, rho, hfa, c=0.0, n0=10.0, kind="gaussian"):
    """Elo family: fixed-gain update  h_a += K_a (y - m), h_b -= K_b (y - m), with K_a = K (1 + c/(1+n_a/n0)) so new
    entrants learn faster (c=0 is classical Elo). Gaussian: m = h_a-h_b+hfa*home (margin units, K dimensionless).
    Logistic: m = sigmoid(...) and the update uses (y - m). Season roll multiplies ratings by rho. Returns m."""
    G = len(y)
    i, j, season = np.asarray(i), np.asarray(j), np.asarray(season)
    y, home = np.asarray(y, float), np.asarray(home, float)
    out = np.empty(G)
    h = [0.0] * n_teams
    last = [-1] * n_teams
    cnt = [0] * n_teams
    for g in range(G):
        a, b, s = int(i[g]), int(j[g]), int(season[g])
        for k in (a, b):
            if last[k] >= 0 and last[k] != s:
                h[k] *= rho
            last[k] = s
        d = h[a] - h[b] + hfa * home[g]
        m = d if kind == "gaussian" else 1.0 / (1.0 + math.exp(-d))
        out[g] = m
        e = y[g] - m
        h[a] += K * (1 + c / (1 + cnt[a] / n0)) * e
        h[b] -= K * (1 + c / (1 + cnt[b] / n0)) * e
        cnt[a] += 1
        cnt[b] += 1
    return out


# ---------------------------------------------------------------- fitting
def gaussian_nll(mean, var, y):
    return float(np.sum(0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var)))


def _unpack(th, kind, freeze=None):
    """th: unconstrained vector -> Params. Order: log q, log r, hfa, logit rho, log tau, log p0 (clipped to stay finite)."""
    ex = lambda v, lo=-18.0, hi=14.0: math.exp(min(max(v, lo), hi))
    d = dict(q=ex(th[0]), r=ex(th[1]), hfa=th[2], rho=1 / (1 + math.exp(-min(max(th[3], -30), 30))),
             tau=ex(th[4]), p0=min(max(ex(th[5]), 1e-3), 5000.0))
    if freeze:
        d.update(freeze)
    return Params(**d)


def fit_filter(i, j, y, home, season, n_teams, kind="gaussian", est_mask=None, free=("q", "r", "hfa", "rho", "tau", "p0"),
               start=None, maxiter=400, full_cov=False):
    """Type-II ML of the filter hyperparameters. The filter runs over all rows (warm-up included) but the
    likelihood only counts rows with est_mask True. `free` selects the parameters estimated; others stay at `start`.
    Returns (Params, nll_at_optimum, optimiser_result)."""
    y = np.asarray(y, float)
    est = np.ones(len(y), bool) if est_mask is None else np.asarray(est_mask)
    base = dict(q=0.05, r=float(np.var(y)) if kind == "gaussian" else 1.0, hfa=0.0, rho=0.8, tau=0.05, p0=1.0)
    if kind == "gaussian":
        base["p0"] = max(float(np.var(y)) * 0.05, 1e-3)
    base.update(start or {})
    names = ["q", "r", "hfa", "rho", "tau", "p0"]
    freeze = {k: base[k] for k in names if k not in free}
    th0 = np.array([math.log(max(base["q"], 1e-8)), math.log(base["r"]), base["hfa"],
                    math.log(min(max(base["rho"], 1e-6), 1 - 1e-6) / (1 - min(max(base["rho"], 1e-6), 1 - 1e-6))), math.log(max(base["tau"], 1e-8)), math.log(max(base["p0"], 1e-3))])
    idx = [names.index(k) for k in free]

    def nll(x):
        th = th0.copy()
        th[idx] = x
        prm = _unpack(th, kind, freeze)
        if kind == "gaussian":
            m, v = run_gaussian(i, j, y, home, season, n_teams, prm, full_cov)
            return gaussian_nll(m[est], v[est], y[est])
        p, _, _ = run_logistic(i, j, y, home, season, n_teams, prm)
        pe = np.clip(p[est], 1e-9, 1 - 1e-9)
        return float(-np.sum(y[est] * np.log(pe) + (1 - y[est]) * np.log(1 - pe)))

    res = minimize(nll, th0[idx], method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-3, "adaptive": True})
    th = th0.copy()
    th[idx] = res.x
    return _unpack(th, kind, freeze), float(res.fun), {"theta": th, "idx": idx, "freeze": freeze, "res": res}


def fit_elo(i, j, y, home, season, n_teams, kind="gaussian", est_mask=None, objective="nll", sd_start=None,
            free_c=True, maxiter=300):
    """Tune Elo (K, rho, hfa, c [, s]) by minimising the same objective on the same window as fit_filter.
    Gaussian: predictive sd s is also fitted (its profile is closed form: s^2 = mean squared error).
    objective 'nll' (log score) or 'crps'."""
    y = np.asarray(y, float)
    est = np.ones(len(y), bool) if est_mask is None else np.asarray(est_mask)

    def build(x):
        K = math.exp(x[0])
        rho = 1 / (1 + math.exp(-x[1]))
        hfa = x[2]
        c = math.exp(x[3]) if free_c else 0.0
        return K, rho, hfa, c

    def loss(x):
        K, rho, hfa, c = build(x)
        m = run_elo(i, j, y, home, season, n_teams, K, rho, hfa, c, kind=kind)
        if kind == "gaussian":
            s2 = float(np.mean((y[est] - m[est]) ** 2))
            if objective == "nll":
                return 0.5 * est.sum() * (math.log(2 * math.pi * s2) + 1)
            s = math.sqrt(s2)
            z = (y[est] - m[est]) / s
            return float(np.sum(s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))))
        pe = np.clip(m[est], 1e-9, 1 - 1e-9)
        return float(-np.sum(y[est] * np.log(pe) + (1 - y[est]) * np.log(1 - pe)))

    x0 = np.array([math.log(0.03 if kind == "gaussian" else 0.05), 1.4, 0.0, math.log(1.0)])
    if sd_start is not None:
        pass
    res = minimize(loss, x0 if free_c else x0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-3, "adaptive": True})
    K, rho, hfa, c = build(res.x)
    out = {"K": K, "rho": rho, "hfa": hfa, "c": c}
    if kind == "gaussian":
        m = run_elo(i, j, y, home, season, n_teams, K, rho, hfa, c, kind=kind)
        out["s"] = math.sqrt(float(np.mean((y[est] - m[est]) ** 2)))
    return out, float(res.fun)


def laplace_hyper_posterior(nll_fn, theta_hat, eps=None):
    """Gaussian (Laplace) posterior over unconstrained hyperparameters: covariance = inverse numerical Hessian of
    the negative log marginal likelihood at the optimum (flat prior on the transformed scale). Eigenvalues are
    floored so the covariance is PSD."""
    theta_hat = np.asarray(theta_hat, float)
    d = len(theta_hat)
    eps = np.full(d, 0.05) if eps is None else eps
    H = np.zeros((d, d))
    f0 = nll_fn(theta_hat)
    for a in range(d):
        for b in range(a, d):
            ea, eb = np.zeros(d), np.zeros(d)
            ea[a], eb[b] = eps[a], eps[b]
            if a == b:
                H[a, a] = (nll_fn(theta_hat + ea) - 2 * f0 + nll_fn(theta_hat - ea)) / eps[a] ** 2
            else:
                H[a, b] = H[b, a] = (nll_fn(theta_hat + ea + eb) - nll_fn(theta_hat + ea - eb)
                                     - nll_fn(theta_hat - ea + eb) + nll_fn(theta_hat - ea - eb)) / (4 * eps[a] * eps[b])
    w, V = np.linalg.eigh(H)
    w = np.maximum(w, 1e-4)
    return V @ np.diag(1 / w) @ V.T, H
