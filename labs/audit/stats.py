"""Auditor's own date-clustered paired comparison (does not use apex.metrics)."""
import numpy as np
from scipy.stats import norm


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def crps(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def cluster_test(diff, cluster, n_boot=20000, seed=7):
    """Mean difference, percentile bootstrap CI over clusters, and a cluster-robust normal p (two-sided)."""
    diff = np.asarray(diff, float)
    _, inv = np.unique(np.asarray(cluster).astype(str), return_inverse=True)
    s, n = np.bincount(inv, weights=diff), np.bincount(inv).astype(float)
    k = len(s)
    m = diff.mean()
    u = s - m * n
    se = np.sqrt(k / (k - 1) * np.sum(u ** 2)) / n.sum()
    rng = np.random.default_rng(seed)
    boots = np.concatenate([s[j].sum(1) / n[j].sum(1) for j in
                            (rng.integers(0, k, (1000, k)) for _ in range(n_boot // 1000))])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(m), "lo": float(lo), "hi": float(hi), "se": float(se),
            "p": float(2 * norm.sf(abs(m / se))) if se > 0 else 1.0, "n": int(len(diff))}


def show(label, r):
    print(f"{label:62s} n={r['n']:7d} delta={r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] p={r['p']:.2e}")
