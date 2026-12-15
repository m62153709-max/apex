"""Proper scoring rules, calibration and date-clustered paired bootstrap."""
import numpy as np
from scipy.stats import norm
from . import SEED

EPS = 1e-12

def brier(y, p): return float(np.mean((p - y) ** 2))
def log_loss_each(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def log_loss(y, p): return float(np.mean(log_loss_each(y, p)))
def accuracy(y, p): return float(np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == (y > 0.5))))

def calibration_bins(y, p, n_bins=10):
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            n, k = int(m.sum()), float(y[m].sum())
            ph = k / n
            z = 1.959964
            den = 1 + z * z / n
            mid = (ph + z * z / (2 * n)) / den
            half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
            out.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": n, "mean_p": float(p[m].mean()),
                        "freq": ph, "freq_lo": float(mid - half), "freq_hi": float(mid + half)})
    return out

def ece(y, p, n_bins=10):
    return float(sum(b["n"] * abs(b["mean_p"] - b["freq"]) for b in calibration_bins(y, p, n_bins)) / len(y))

def crps_gaussian_each(y, mu, sigma):
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))

def paired_bootstrap(diff, clusters, n_boot=4000, seed=SEED):
    """CI for mean(diff), resampling whole clusters (e.g. match days) to respect dependence."""
    diff = np.asarray(diff, float)
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    counts = np.bincount(inv).astype(float)
    k = len(sums)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, k, k)
        boots[i] = sums[j].sum() / counts[j].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)], "p": float(min(1.0, max(p, 1 / n_boot))),
            "n": int(len(diff)), "n_clusters": int(k)}

def pmf_scores(y, pmf):
    """y: int array; pmf: (n, K) over 0..K-1 (top bin absorbs the tail). Exact discrete CRPS, log score, coverage."""
    y = y.astype(int)
    if (y < 0).any():
        raise ValueError("count outcomes must be non-negative")
    K = pmf.shape[1]
    # CRPS uses the real outcome, so a short support is not rewarded on tail events
    full = np.pad(np.cumsum(pmf, axis=1), ((0, 0), (0, max(0, int(y.max()) + 1 - K))), constant_values=1.0)
    crps = ((full - (np.arange(full.shape[1])[None, :] >= y[:, None])) ** 2).sum(axis=1)
    y = np.minimum(y, K - 1)  # log score and coverage treat the top bin as "K-1 or more"
    cdf = np.cumsum(pmf, axis=1)
    k = np.arange(K)
    logs = -np.log(np.clip(pmf[np.arange(len(y)), y], EPS, 1))
    mean = pmf @ k
    cover = {}
    for lvl in (50, 80, 95):
        lo = (cdf < (1 - lvl / 100) / 2 - 1e-12).sum(axis=1)
        hi = (cdf < 1 - (1 - lvl / 100) / 2 - 1e-12).sum(axis=1)
        cover[lvl] = (y >= lo) & (y <= hi)
    return crps, logs, mean, cover

def quantile_crps_each(y, q, levels):
    """CRPS approximated as 2 * integral of pinball loss over tau in (0,1).

    Each quantile level is weighted by the width of the tau interval it represents (interval edges at
    midpoints between levels, 0 and 1 at the ends), so unequally spaced levels are not over-weighted.
    Equal spacing reproduces the plain mean. q: (n, len(levels))."""
    levels = np.asarray(levels, float)
    order = np.argsort(levels)
    levels, q = levels[order], np.asarray(q)[:, order]
    edges = np.concatenate([[0.0], (levels[1:] + levels[:-1]) / 2, [1.0]])
    w = np.diff(edges)
    d = y[:, None] - q
    return 2 * np.sum(w * np.maximum(levels * d, (levels - 1) * d), axis=1)
