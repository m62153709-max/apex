"""Scoring helpers: NB pmfs, conditional (true minutes) and unconditional (minute nodes x p_play) evaluation."""
import numpy as np, pandas as pd
from scipy.special import gammaln
from apex.metrics import pmf_scores
from labs.basketball.phase2 import models as M
from labs.basketball.phase3.perf import core as C


def nb_pmf(mu, phi, K):
    """mu, phi: (n,) -> (n,K) with top bin = tail."""
    mu = np.clip(mu, 1e-5, None)[:, None]
    r = (1.0 / np.clip(phi, 1e-3, None))[:, None]
    k = np.arange(K - 1)[None, :]
    lp = gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu))
    p = np.exp(lp)
    out = np.concatenate([p, np.clip(1 - p.sum(1, keepdims=True), 0, None)], 1)
    return out / out.sum(1, keepdims=True)


def nb_pmf_nodes(rate, nodes, phi, K, chunk=3000):
    out = np.zeros((len(rate), K))
    for i in range(0, len(rate), chunk):
        sl = slice(i, i + chunk)
        q = nodes.shape[1]
        mu = (rate[sl, None] * nodes[sl]).reshape(-1)
        ph = np.repeat(phi[sl], q)
        out[sl] = nb_pmf(mu, ph, K).reshape(-1, q, K).mean(1)
    return out


def uncond(p, pp):
    o = p * pp[:, None]
    o[:, 0] += 1 - pp
    return o / o.sum(1, keepdims=True)


def score(y, pmf):
    c, l, mean, cov = pmf_scores(y, pmf)
    return {"crps": c, "logs": l, "mean": mean, "cov": cov}


def pit_hist(y, pmf, bins=10, seed=0):
    rng = np.random.default_rng(seed)
    y = np.minimum(y.astype(int), pmf.shape[1] - 1)
    cdf = np.cumsum(pmf, 1)
    hi = cdf[np.arange(len(y)), y]
    lo = hi - pmf[np.arange(len(y)), y]
    u = lo + rng.random(len(y)) * (hi - lo)
    return np.histogram(u, bins=bins, range=(0, 1))[0] / len(y)
