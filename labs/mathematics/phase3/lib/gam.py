"""Penalised-spline GAM via statsmodels GLMGam (cubic B-splines, quadratic penalty alpha*||D2 b||^2).

fit_gam(Xlin, Xsmooth, y, family, alpha)  fits one model; cv_gam chooses alpha (shared across terms) by held-out
deviance on a chronological split (train rows first), never random folds, because rows are time ordered.
The statsmodels GLMGam penalty is on the 2nd derivative integral of each smooth; alpha is on that scale.
"""
import numpy as np
import statsmodels.api as sm
from statsmodels.gam.api import BSplines, GLMGam


def fit_gam(Xlin, Xs, y, family=None, alpha=1.0, df=8, degree=3, offset=None, exposure=None):
    family = family or sm.families.Poisson()
    bs = BSplines(np.asarray(Xs, float), df=[df] * np.asarray(Xs).shape[1], degree=[degree] * np.asarray(Xs).shape[1],
                  include_intercept=False)
    Xl = sm.add_constant(np.asarray(Xlin, float), has_constant="add")
    mod = GLMGam(np.asarray(y, float), exog=Xl, smoother=bs, alpha=alpha, family=family, offset=offset,
                 exposure=exposure)
    res = mod.fit()
    return res, bs


def predict_gam(res, bs, Xlin, Xs, offset=None):
    Xl = sm.add_constant(np.asarray(Xlin, float), has_constant="add")
    return res.predict(exog=Xl, exog_smooth=np.asarray(Xs, float), offset=offset)


def cv_gam(Xlin, Xs, y, alphas, family=None, df=8, train_frac=0.8, deviance=None):
    family = family or sm.families.Poisson()
    n = len(y)
    k = int(n * train_frac)
    best = None
    out = {}
    for a in alphas:
        res, bs = fit_gam(Xlin[:k], Xs[:k], y[:k], family, a, df)
        mu = np.asarray(predict_gam(res, bs, Xlin[k:], Xs[k:]))
        dev = float(np.sum(family.resid_dev(y[k:], mu) ** 2))
        out[a] = dev
        if best is None or dev < out[best]:
            best = a
    return best, out
