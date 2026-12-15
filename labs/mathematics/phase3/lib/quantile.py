"""Penalised quantile regression.

Objective  sum_i rho_tau(y_i - x_i b) + lam * b' P b   (rho_tau = check loss; intercept and linear terms unpenalised).
Solved by the majorise-minimise IRLS of Hunter & Lange (2000): rho_tau(r) <= r^2 / (4(|r_k|+eps)) + (tau-1/2) r + c,
giving ridge-type normal equations  (X'AX + lam P) b = X'A y + (tau - 1/2) X'1,  a_i = 1/(2(|r_i|+eps)).
Convergence is monotone in the (smoothed) objective. Additive model: P-spline (cubic B-spline, second-difference
penalty) blocks for chosen columns + linear remainder. Quantile crossing is removed by rearrangement (sorting,
Chernozhukov et al. 2010), which never increases the pinball/CRPS loss of any proper level weighting.
"""
import numpy as np
from sklearn.preprocessing import SplineTransformer


def enforce_monotone(q):
    return np.sort(np.asarray(q, float), axis=1)


def fit_quantile_irls(X, y, tau, pen=None, lam=0.0, w=None, b0=None, iters=60, eps0=None, tol=1e-6):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    pen = np.zeros((p, p)) if pen is None else pen
    w = np.ones(n) if w is None else np.asarray(w, float)
    if b0 is None:
        A = (X.T * w) @ X + lam * pen + 1e-8 * np.eye(p)
        b = np.linalg.solve(A, (X.T * w) @ y)
    else:
        b = b0.copy()
    scale = float(np.std(y)) + 1e-9
    eps = scale * 1e-3 if eps0 is None else eps0
    last = np.inf
    for it in range(iters):
        r = y - X @ b
        a = w / (2 * (np.abs(r) + eps))
        XtA = X.T * a
        rhs = XtA @ y + (tau - 0.5) * (X.T @ w)
        b_new = np.linalg.solve(XtA @ X + lam * pen + 1e-9 * np.eye(p), rhs)
        r = y - X @ b_new
        obj = float(np.sum(w * np.maximum(tau * r, (tau - 1) * r)) + lam * b_new @ pen @ b_new)
        done = abs(last - obj) < tol * max(1.0, abs(obj))
        b, last = b_new, obj
        if done:
            break
    return b


class AdditiveQuantile:
    """Quantile regression with optional P-spline smooth columns. Standardises features; fits all taus (warm starts)."""

    def __init__(self, taus, smooth=(), n_knots=6, degree=3, lam=1.0, linear_lam=1e-3):
        self.taus = np.asarray(taus, float)
        self.smooth = list(smooth)       # indices of columns that get a spline basis
        self.n_knots, self.degree, self.lam, self.linear_lam = n_knots, degree, lam, linear_lam

    def _design(self, X, fit=False):
        X = np.asarray(X, float)
        if fit:
            self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        blocks = [np.ones((len(Z), 1)), Z]
        if self.smooth:
            if fit:
                self.sp_ = SplineTransformer(n_knots=self.n_knots, degree=self.degree, knots="quantile",
                                             extrapolation="constant", include_bias=False).fit(Z[:, self.smooth])
            blocks.append(self.sp_.transform(Z[:, self.smooth]))
        D = np.hstack(blocks)
        if fit:
            p0, p1 = 1 + Z.shape[1], D.shape[1]
            P = np.zeros((D.shape[1], D.shape[1]))
            P[1:p0, 1:p0] = np.eye(p0 - 1) * self.linear_lam
            if self.smooth:
                nb = self.sp_.n_features_out_ // len(self.smooth)
                for k in range(len(self.smooth)):
                    s = p0 + k * nb
                    Dm = np.diff(np.eye(nb), 2, axis=0)
                    P[s:s + nb, s:s + nb] = Dm.T @ Dm + 1e-6 * np.eye(nb)
            self.P_ = P
        return D

    def fit(self, X, y, w=None):
        D = self._design(X, fit=True)
        self.B_ = []
        b = None
        for t in np.sort(self.taus):
            b = fit_quantile_irls(D, y, t, self.P_, self.lam, w=w, b0=b)
            self.B_.append(b)
        self.B_ = np.array(self.B_)
        self.order_ = np.argsort(np.argsort(self.taus))
        return self

    def predict(self, X, monotone=True):
        q = self._design(X) @ self.B_.T
        q = q[:, self.order_]
        return enforce_monotone(q) if monotone else q


def xgb_quantiles(X, y, taus, X_new, n_estimators=250, max_depth=4, learning_rate=0.04, min_child_weight=30, seed=0,
                  n_jobs=2):
    from xgboost import XGBRegressor
    m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.asarray(taus), n_estimators=n_estimators,
                     max_depth=max_depth, learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.8,
                     min_child_weight=min_child_weight, tree_method="hist", n_jobs=n_jobs, random_state=seed)
    m.fit(X, y)
    return enforce_monotone(m.predict(X_new))
