"""Gaussian copula over (pts, reb, ast, fg3m) conditional on playing, for joint PRA and correlation recovery.
Marginals: conditional NB at true minutes (cond) or minute-node mixture (unc, pp-weighted). Correlation estimated
from randomized-PIT normal scores of the TRAINING season(s) (one-step-ahead filter predictions, by position group)."""
import numpy as np
from scipy.stats import norm
from labs.basketball.phase3.perf import evalu as V

ST = ["pts", "reb", "ast", "fg3m"]


def rand_z(y, pmf, rng):
    y = np.minimum(y.astype(int), pmf.shape[1] - 1)
    cdf = np.cumsum(pmf, 1)
    hi = cdf[np.arange(len(y)), y]
    lo = hi - pmf[np.arange(len(y)), y]
    u = np.clip(lo + rng.random(len(y)) * (hi - lo), 1e-6, 1 - 1e-6)
    return norm.ppf(u)


def corr_from_z(Z):
    return np.corrcoef(Z.T)


def sample_pra(pmfs, corr, S=300, seed=0, chunk=3000):
    """pmfs: {stat: (n,K)} marginals; returns samples (n,S,len(ST)) via Gaussian copula inverse-cdf lookup."""
    rng = np.random.default_rng(seed)
    n = next(iter(pmfs.values())).shape[0]
    L = np.linalg.cholesky(corr + 1e-6 * np.eye(len(ST)))
    out = np.zeros((n, S, len(ST)), np.int16)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        z = rng.standard_normal((min(chunk, n - i), S // 2, len(ST))) @ L.T
        z = np.concatenate([z, -z], 1)
        u = norm.cdf(z)
        for j, st in enumerate(ST):
            cdf = np.cumsum(pmfs[st][sl], 1)
            out[sl, :, j] = (u[:, :, j][:, :, None] > cdf[:, None, :-1]).sum(2)
    return out


def pra_crps_from_samples(samp, y):
    """Empirical-sample CRPS of PRA: E|X-y| - 0.5 E|X-X'| (unbiased pairing over sample halves)."""
    x = samp[:, :, 0].astype(float) + samp[:, :, 1] + samp[:, :, 2]
    a = np.abs(x - y[:, None]).mean(1)
    h = x.shape[1] // 2
    b = np.abs(x[:, :h] - x[:, h:]).mean(1)
    return a - 0.5 * b
