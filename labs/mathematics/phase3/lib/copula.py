"""Gaussian copula for (discrete) count margins.

Estimation: distributional transform u = F(y-1) + V (F(y) - F(y-1)), V~U(0,1), then normal scores z = Phi^-1(u); the
copula correlation is the correlation of the scores (consistent for continuous-latent Gaussian-copula; for discrete
margins it is the standard 'jittered' estimator and is slightly attenuated at low counts). Sampling: z ~ N(0,R),
y_k = F_k^-1(Phi(z_k)). Joint scores are sample-based (energy score, CRPS of linear combinations).
"""
import numpy as np
from scipy.stats import norm


def pit_jitter(y, cdf_hi, cdf_lo, rng):
    v = rng.random(len(y))
    return np.clip(cdf_lo + v * (cdf_hi - cdf_lo), 1e-9, 1 - 1e-9)


def nearest_corr(R, eps=1e-6):
    w, V = np.linalg.eigh((R + R.T) / 2)
    w = np.maximum(w, eps)
    A = V @ np.diag(w) @ V.T
    d = np.sqrt(np.diag(A))
    return A / np.outer(d, d)


def fit_gaussian_copula(U):
    Z = norm.ppf(np.clip(U, 1e-9, 1 - 1e-9))
    return nearest_corr(np.corrcoef(Z, rowvar=False))


def sample_uniforms(R, n, rng):
    L = np.linalg.cholesky(R)
    return norm.cdf(rng.standard_normal((n, R.shape[0])) @ L.T)


def energy_score(y, S):
    """Energy score of a joint forecast with samples S (m, d) against y (d,): E||X-y|| - 0.5 E||X-X'||."""
    m = len(S)
    t1 = np.mean(np.linalg.norm(S - y, axis=1))
    half = S[: m // 2], S[m // 2: 2 * (m // 2)]
    t2 = np.mean(np.linalg.norm(half[0] - half[1], axis=1))
    return float(t1 - 0.5 * t2)
