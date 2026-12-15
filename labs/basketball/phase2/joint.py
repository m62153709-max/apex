"""Joint distribution of points + rebounds + assists from shared minutes (and an optional shared game factor)."""
import numpy as np
from scipy.stats import gamma as gamma_dist

from labs.basketball.phase2 import models as M

PARTS = ["pts", "reb", "ast"]
NFFT = 128
G_NODES = 5


def g_nodes(shape):
    if not np.isfinite(shape):
        return np.ones(1)
    lv = (np.arange(G_NODES) + 0.5) / G_NODES
    x = gamma_dist.ppf(lv, shape, scale=1 / shape)
    return x / x.mean()


def idiosyncratic_size(r, shape):
    """Per-stat size once the shared factor carries variance 1/shape, keeping the marginal variance."""
    if not np.isfinite(shape):
        return r
    ratio = (1 + 1 / r) / (1 + 1 / shape) - 1
    return float(1 / ratio) if ratio > 1e-4 else 1e4


def _nb_table(mu, size, K):
    k = np.arange(K, dtype=np.float32)
    c = (M.gammaln(k + size) - M.gammaln(size) - M.gammaln(k + 1)).astype(np.float32)
    mu = np.clip(mu, 1e-4, None).astype(np.float32)[..., None]
    return np.exp(c + size * np.log(size / (size + mu)) + k * np.log(mu / (size + mu)))


def joint_pmf(rates, nodes, sizes, shape, chunk=1500):
    """pmf of the sum, conditional on playing. rates: {stat: (n,)}; nodes: (n, Q) minutes."""
    nodes = nodes[:, 1::2]
    n, K = len(nodes), M.KMAX["pra"]
    gs = g_nodes(shape).astype(np.float32)
    sz = {s: idiosyncratic_size(sizes[s], shape) for s in PARTS}
    out = np.zeros((n, K), np.float32)
    for i in range(0, n, chunk):
        expo = nodes[i:i + chunk, :, None] * gs[None, None, :]
        prod = None
        for s in PARTS:
            tab = _nb_table(rates[s][i:i + chunk, None, None] * expo, sz[s], M.KMAX[s])
            tab[..., -1] += np.clip(1 - tab.sum(-1), 0, None)
            ft = np.fft.rfft(tab, NFFT, axis=-1).astype(np.complex64)
            prod = ft if prod is None else prod * ft
        full = np.fft.irfft(prod.mean(axis=(1, 2)), NFFT, axis=-1)[:, :K]
        out[i:i + chunk] = np.clip(full, 0, None)
    out[:, -1] += np.clip(1 - out.sum(1), 0, None)
    return out / out.sum(1, keepdims=True)


def convolve_marginals(pmfs):
    """Independent convolution of conditional marginals."""
    ft = np.prod([np.fft.rfft(p, NFFT, axis=1) for p in pmfs], axis=0)
    out = np.clip(np.fft.irfft(ft, NFFT, axis=1)[:, :M.KMAX["pra"]], 0, None).astype(np.float32)
    out[:, -1] += np.clip(1 - out.sum(1), 0, None)
    return out / out.sum(1, keepdims=True)


def fit_shape(y_pra, rates, minutes, sizes, rows=6000, seed=0):
    """Shared-factor shape by training log-likelihood of the combined total (at realised minutes)."""
    idx = np.random.default_rng(seed).choice(len(y_pra), min(rows, len(y_pra)), replace=False)
    nodes = np.repeat(np.clip(minutes[idx], 0.5, None)[:, None], 2, axis=1)
    y = np.minimum(y_pra[idx].astype(int), M.KMAX["pra"] - 1)
    res = {}
    for shape in (10.0, 20.0, 40.0, 80.0, 200.0, np.inf):
        p = joint_pmf({s: rates[s][idx] for s in PARTS}, nodes, sizes, shape)
        res[shape] = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, None))))
    return min(res, key=res.get), res
