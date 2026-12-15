"""Conformal recalibration of probabilistic forecasts using only past outcomes (no new covariates).

levelwise_shift   split-conformal shift per quantile level: delta_tau = the ceil((n+1)tau)/n empirical quantile of
                  y - q_tau on a calibration set, so P(y <= q_tau + delta) >= tau marginally under exchangeability.
cqr_width         Romano et al. conformalised quantile regression for a central interval [q_lo, q_hi].
scale_conformal   multiplicative sigma correction for Gaussian forecasts: k such that the calibration |z| quantile
                  matches the nominal level, applied to every level.
rolling_levelwise online version: the shift for day d uses only residuals of events from earlier days within the
                  last `window` events (adaptive to drift; exchangeability is only approximate).
"""
import math

import numpy as np
from scipy.stats import norm


def _emp_q(x, p):
    n = len(x)
    k = min(max(int(math.ceil((n + 1) * p)), 1), n)
    return np.sort(x)[k - 1]


def levelwise_shift(q_cal, y_cal, levels):
    levels = np.asarray(levels, float)
    return np.array([_emp_q(y_cal - q_cal[:, k], levels[k]) for k in range(len(levels))])


def apply_shift(q, delta):
    return np.sort(q + delta[None, :], axis=1)


def cqr_width(q_lo, q_hi, y, alpha):
    e = np.maximum(q_lo - y, y - q_hi)
    return _emp_q(e, 1 - alpha)


def scale_conformal(mu_cal, sigma_cal, y_cal, levels=(0.5, 0.8, 0.9, 0.95)):
    """One multiplicative factor: geometric-style average over central levels of the factor that makes coverage match."""
    z = np.abs(y_cal - mu_cal) / sigma_cal
    ks = [_emp_q(z, l) / norm.ppf(0.5 + l / 2) for l in levels]
    return float(np.exp(np.mean(np.log(ks))))


def rolling_levelwise(q, y, day, levels, window=5000, min_cal=300):
    """Returns adjusted quantiles using, for each day, residuals from strictly earlier days (last `window` events).
    day: integer day index (sortable). Rows with fewer than min_cal prior events are returned unadjusted."""
    q, y, day = np.asarray(q, float), np.asarray(y, float), np.asarray(day)
    order = np.argsort(day, kind="stable")
    qs, ys, ds = q[order], y[order], day[order]
    out = qs.copy()
    resid = ys[:, None] - qs
    starts = np.r_[0, np.nonzero(np.diff(ds))[0] + 1, len(ds)]
    for a, b in zip(starts[:-1], starts[1:]):
        lo = max(0, a - window)
        if a - lo < min_cal:
            continue
        R = resid[lo:a]
        n = len(R)
        for k, t in enumerate(levels):
            kk = min(max(int(math.ceil((n + 1) * t)), 1), n)
            out[a:b, k] = qs[a:b, k] + np.partition(R[:, k], kk - 1)[kk - 1]
    out = np.sort(out, axis=1)
    res = np.empty_like(out)
    res[order] = out
    return res
