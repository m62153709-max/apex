"""Monte Carlo and scoring helpers (all proper scores; quantile CRPS delegates to apex.metrics)."""
import numpy as np
from scipy.stats import norm

from apex import metrics as M


def crps_samples(y, S):
    """CRPS for sample forecasts. y: (n,), S: (n, m). CRPS = E|X-y| - 0.5 E|X-X'| using the sorted-sample identity
    (exact for the empirical distribution, O(m log m))."""
    S = np.sort(np.asarray(S, float), axis=1)
    n, m = S.shape
    t1 = np.mean(np.abs(S - y[:, None]), axis=1)
    k = np.arange(1, m + 1)
    t2 = (2.0 / (m * m)) * np.sum((2 * k - m - 1) * S, axis=1)   # = E|X-X'| / ... see test against closed form
    return t1 - 0.5 * t2 * 1.0


def pinball_each(y, q, levels):
    levels = np.asarray(levels, float)
    d = y[:, None] - q
    return np.maximum(levels * d, (levels - 1) * d)


def quantile_crps(y, q, levels):
    """Level-weighted CRPS approximation (apex.metrics.quantile_crps_each, the audited version)."""
    return M.quantile_crps_each(np.asarray(y, float), q, levels)


def sample_quantiles(S, levels):
    return np.quantile(S, levels, axis=1).T


def _A(mu, s2):
    s = np.sqrt(s2)
    return mu * (2 * norm.cdf(mu / s) - 1) + 2 * s * norm.pdf(mu / s)


def gaussian_mixture_crps(y, mu, var, w=None):
    """Closed-form CRPS of an equally (or w-) weighted Gaussian mixture. mu, var: (n, K)."""
    n, K = mu.shape
    w = np.full(K, 1.0 / K) if w is None else np.asarray(w, float)
    t1 = (w * _A(y[:, None] - mu, var)).sum(axis=1)
    t2 = np.zeros(n)
    for a in range(K):
        t2 += w[a] * (w * _A(mu[:, [a]] - mu, var[:, [a]] + var)).sum(axis=1)
    return t1 - 0.5 * t2


def gaussian_mixture_moments(mu, var, w=None):
    K = mu.shape[1]
    w = np.full(K, 1.0 / K) if w is None else np.asarray(w, float)
    m = (w * mu).sum(axis=1)
    v = (w * (var + mu ** 2)).sum(axis=1) - m ** 2
    return m, v


def gaussian_mixture_cdf(x, mu, var, w=None):
    K = mu.shape[1]
    w = np.full(K, 1.0 / K) if w is None else np.asarray(w, float)
    return (w * norm.cdf((x[:, None] - mu) / np.sqrt(var))).sum(axis=1)


def mc_se(x, batches=20):
    """Batch-means standard error of a mean (for simulation convergence reporting)."""
    x = np.asarray(x, float)
    b = np.array_split(x, batches)
    return float(np.std([c.mean() for c in b], ddof=1) / np.sqrt(batches))


def pit_gaussian(y, mu, sigma):
    return norm.cdf((y - mu) / sigma)


def coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))
