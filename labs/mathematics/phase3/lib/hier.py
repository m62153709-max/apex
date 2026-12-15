"""Hierarchical models.

hier_gaussian_em      y = X b + u_g + e;  u_g ~ N(0, su2), e ~ N(0, se2). ECM: closed-form posterior of u (conjugate),
                      b by least squares on y - u_hat, variances from expected sufficient statistics. ML (not REML).
crossed_ratings_em    y = a_i - a_j + hfa*home + e;  a_k ~ N(0, su2) (prior mean 0). Posterior mean = ridge with
                      lambda = se2/su2; su2, se2 by EM using the exact posterior covariance (dense, n <= ~2000).
ridge_ratings         same posterior mean for a fixed lambda (reference; CV-tuned lambda is the ridge baseline).
iterative_srs         simple-rating-system fixed point  a_i = mean_g(margin_g - a_opp)  (damped, shrunk by n_i/(n_i+k)).
hier_count_laplace    count regression with a random intercept: y ~ Poisson/NegBin(mu), log mu = X b + offset + u_g,
                      u_g ~ N(0, su2). Laplace approximation to the integral over u (exact diagonal Hessian block for
                      group indicators), b by Newton/IRLS, su2 by maximising the Laplace marginal likelihood
                      (golden-section on log su2). NegBin dispersion alpha (var = mu + alpha mu^2) fixed or profiled.
                      Posterior of b is the Gaussian N(b_hat, (X'WX)^-1) (conditional on u_hat, su2) for MC propagation.
"""
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, digamma


def hier_gaussian_em(y, X, g, iters=500, tol=1e-9):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    g = np.asarray(g)
    ug, inv = np.unique(g, return_inverse=True)
    G = len(ug)
    n_g = np.bincount(inv, minlength=G).astype(float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    se2 = float(np.var(y - X @ b)) + 1e-9
    su2 = se2 / 4
    u = np.zeros(G)
    prev = -np.inf
    for _ in range(iters):
        r = y - X @ b
        s = np.bincount(inv, weights=r, minlength=G)
        pv = 1 / (n_g / se2 + 1 / su2)
        u = pv * s / se2
        b = np.linalg.lstsq(X, y - u[inv], rcond=None)[0]
        res = y - X @ b - u[inv]
        se2 = float(np.mean(res ** 2 + pv[inv]))
        su2 = float(np.mean(u ** 2 + pv))
        ll = _marg_ll_gauss(y, X, b, inv, G, su2, se2)
        if abs(ll - prev) < tol * max(1, abs(ll)):
            break
        prev = ll
    return {"beta": b, "u": u, "groups": ug, "su2": su2, "se2": se2, "post_var": pv, "loglik": ll}


def _marg_ll_gauss(y, X, b, inv, G, su2, se2):
    r = y - X @ b
    n_g = np.bincount(inv, minlength=G)
    s = np.bincount(inv, weights=r, minlength=G)
    ss = np.bincount(inv, weights=r * r, minlength=G)
    # block covariance se2 I + su2 11'
    quad = (ss - su2 * s ** 2 / (se2 + n_g * su2)) / se2
    logdet = n_g * math.log(se2) + np.log1p(n_g * su2 / se2)
    return float(-0.5 * np.sum(quad + logdet + n_g * math.log(2 * math.pi)))


def _design(i, j, n):
    G = len(i)
    D = np.zeros((G, n))
    D[np.arange(G), i] += 1.0
    D[np.arange(G), j] -= 1.0
    return D


def ridge_ratings(y, i, j, home, n, lam, hfa=None):
    """Posterior-mean ratings for fixed lambda; hfa estimated jointly (unpenalised) when None."""
    y = np.asarray(y, float)
    D = _design(np.asarray(i), np.asarray(j), n)
    h = np.asarray(home, float)
    A = np.hstack([D, h[:, None]]) if hfa is None else D
    t = y if hfa is None else y - hfa * h
    pen = np.eye(A.shape[1]) * lam
    if hfa is None:
        pen[-1, -1] = 1e-9
    sol = np.linalg.solve(A.T @ A + pen, A.T @ t)
    return sol[:n], (sol[n] if hfa is None else hfa)


def crossed_ratings_em(y, i, j, home, n, iters=300, tol=1e-8):
    y = np.asarray(y, float)
    i, j = np.asarray(i), np.asarray(j)
    h = np.asarray(home, float)
    D = _design(i, j, n)
    A = np.hstack([D, h[:, None]])
    G = len(y)
    se2 = float(np.var(y))
    su2 = se2 / 10
    prev = -np.inf
    AtA, Aty = A.T @ A, A.T @ y
    for _ in range(iters):
        pen = np.diag(np.r_[np.full(n, se2 / su2), 1e-9])
        C = np.linalg.inv(AtA + pen)              # posterior cov / se2
        sol = C @ Aty
        a = sol[:n]
        res = y - A @ sol
        tr = np.trace(AtA @ C)                    # effective dof incl. hfa
        # E-step expected sufficient statistics: E||y-Ax||^2 = res^2 + se2 * tr(A C A') ; E||a||^2 = ||a||^2 + se2 tr(C_aa)
        se2_new = float((res @ res + se2 * tr) / G)
        su2_new = float((a @ a + se2 * np.trace(C[:n, :n])) / n)
        ll = -0.5 * G * math.log(se2_new)
        if abs(se2_new - se2) < tol * se2 and abs(su2_new - su2) < tol * su2:
            se2, su2 = se2_new, su2_new
            break
        se2, su2 = se2_new, su2_new
    pen = np.diag(np.r_[np.full(n, se2 / su2), 1e-9])
    C = np.linalg.inv(AtA + pen)
    sol = C @ Aty
    return {"rating": sol[:n], "hfa": float(sol[n]), "su2": su2, "se2": se2, "lambda": se2 / su2,
            "post_var": se2 * np.diag(C)[:n], "cov": se2 * C}


def iterative_srs(y, i, j, home, n, shrink=0.0, iters=200, damp=1.0, hfa=0.0):
    """Fixed-point SRS: rating_k = sum over games of (margin_k - opponent rating) / (n_k + shrink)."""
    y = np.asarray(y, float) - hfa * np.asarray(home, float)
    i, j = np.asarray(i), np.asarray(j)
    nk = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    a = np.zeros(n)
    for _ in range(iters):
        s = np.bincount(i, weights=y + a[j], minlength=n) + np.bincount(j, weights=-y + a[i], minlength=n)
        new = s / np.maximum(nk + shrink, 1e-9)
        new -= new[nk > 0].mean()
        a = damp * new + (1 - damp) * a
    return a


# ------------------------------------------------------------ count GLMM
def _nb_ll(y, mu, alpha):
    if alpha <= 1e-8:
        return y * np.log(mu) - mu - gammaln(y + 1)
    r = 1 / alpha
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))


def _wls_irls(y, X, off, u_g, alpha, beta, iters=30):
    for _ in range(iters):
        eta = np.clip(X @ beta + off + u_g, -20, 20)
        mu = np.exp(eta)
        w = mu / (1 + alpha * mu)
        z = eta - off - u_g + (y - mu) / mu
        XtW = X.T * w
        new = np.linalg.solve(XtW @ X + 1e-8 * np.eye(X.shape[1]), XtW @ z)
        if np.max(np.abs(new - beta)) < 1e-8:
            beta = new
            break
        beta = new
    return beta


def hier_count_laplace(y, X, g, offset=None, alpha=0.0, su2=None, inner=40, tol=1e-7):
    """See module docstring. X must include an intercept column. Returns dict with beta, u (per group),
    su2, alpha, loglik (Laplace marginal), cov_beta, group ids."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    ug, inv = np.unique(np.asarray(g), return_inverse=True)
    G = len(ug)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    beta0 = np.zeros(X.shape[1])
    beta0[0] = math.log(max(y.mean(), 1e-3)) - off.mean() if np.all(X[:, 0] == 1) else 0.0

    def fit_given(s2, beta, u):
        for _ in range(inner):
            ub = u[inv]
            beta_new = _wls_irls(y, X, off, ub, alpha, beta, iters=8)
            eta = np.clip(X @ beta_new + off + ub, -20, 20)
            mu = np.exp(eta)
            w = mu / (1 + alpha * mu)
            grad = np.bincount(inv, weights=(y - mu) / (1 + alpha * mu), minlength=G) - u / s2
            hess = np.bincount(inv, weights=w, minlength=G) + 1 / s2
            u_new = u + grad / hess
            done = max(np.max(np.abs(beta_new - beta)), np.max(np.abs(u_new - u))) < tol
            beta, u = beta_new, u_new
            if done:
                break
        return beta, u

    def laplace_ll(s2, beta, u):
        eta = np.clip(X @ beta + off + u[inv], -20, 20)
        mu = np.exp(eta)
        w = mu / (1 + alpha * mu)
        hess = np.bincount(inv, weights=w, minlength=G) + 1 / s2
        ll = float(np.sum(_nb_ll(y, mu, alpha)) - 0.5 * np.sum(u ** 2) / s2 - 0.5 * G * math.log(s2)
                   - 0.5 * np.sum(np.log(hess)))
        return ll

    state = {"beta": beta0, "u": np.zeros(G)}

    def obj(ls2):
        s2 = math.exp(ls2)
        b, u = fit_given(s2, state["beta"], state["u"])
        state["beta"], state["u"] = b, u
        return -laplace_ll(s2, b, u)

    if su2 is None:
        r = minimize_scalar(obj, bounds=(-9, 1.5), method="bounded", options={"xatol": 1e-3})
        su2 = math.exp(r.x)
    beta, u = fit_given(su2, state["beta"], state["u"])
    eta = np.clip(X @ beta + off + u[inv], -20, 20)
    mu = np.exp(eta)
    w = mu / (1 + alpha * mu)
    cov = np.linalg.inv((X.T * w) @ X + 1e-8 * np.eye(X.shape[1]))
    return {"beta": beta, "u": u, "groups": ug, "su2": su2, "alpha": alpha, "loglik": laplace_ll(su2, beta, u),
            "cov_beta": cov, "post_var_u": 1 / (np.bincount(inv, weights=w, minlength=G) + 1 / su2)}


def nb_alpha_ml(y, mu):
    """ML dispersion for fixed means (1-d)."""
    f = lambda la: -np.sum(_nb_ll(y, mu, math.exp(la)))
    return math.exp(minimize_scalar(f, bounds=(-9, 3), method="bounded").x)
