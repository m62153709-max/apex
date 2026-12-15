"""Scoring of game-level predictive distributions: win log loss, margin / total log score and discrete CRPS."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from apex import metrics as M

from . import discrete as DS

MOFF, TN = 90, 181


def comp_arrays(comps, kmax=9):
    """comps: list of [(w, mm, vm, mt, vt)] -> arrays (G,K) padded with zero weights."""
    G = len(comps)
    W, MM, VM, MT, VT = (np.zeros((G, kmax)) for _ in range(5))
    for i, cm in enumerate(comps):
        if not cm:
            continue
        w = np.array([c[0] for c in cm]); w = w / w.sum()
        k = len(cm)
        W[i, :k] = w
        MM[i, :k], VM[i, :k], MT[i, :k], VT[i, :k] = (np.array([c[j] for c in cm]) for j in (1, 2, 3, 4))
    return W, MM, VM, MT, VT


def gaussian_mix(W, MM, VM, MT, VT, s_m, s_t, sd_scale=1.0):
    """Mixture-of-Gaussians (discretised) margin and total pmfs.  s_m, s_t observation noise sds."""
    G, K = W.shape
    pm, pt = np.zeros((G, TN)), np.zeros((G, TN))
    for k in range(K):
        live = W[:, k] > 0
        if not live.any():
            continue
        sdm = sd_scale * np.sqrt(VM[:, k] + s_m ** 2)
        sdt = sd_scale * np.sqrt(VT[:, k] + s_t ** 2)
        pm[live] += W[live, k:k + 1] * DS.gauss_pmf(MM[live, k], sdm[live], -MOFF, TN)
        pt[live] += W[live, k:k + 1] * DS.gauss_pmf(MT[live, k], sdt[live], 0, TN)
    return pm, pt


def discrete_mix(W, MM, MT, params, chunk=1500):
    G, K = W.shape
    pm, pt = np.zeros((G, TN)), np.zeros((G, TN))
    Cn = DS.compound_table(params)
    for k in range(K):
        idx = np.where(W[:, k] > 0)[0]
        for s in range(0, len(idx), chunk):
            j = idx[s:s + chunk]
            mu_h, mu_a = (MT[j, k] + MM[j, k]) / 2, (MT[j, k] - MM[j, k]) / 2
            ph, pa = DS.score_pmf(mu_h, mu_a, params, Cn)
            mar, tot = _from_team(ph, pa, params)
            pm[j] += W[j, k:k + 1] * mar
            pt[j] += W[j, k:k + 1] * tot
    return pm, pt


def _from_team(ph, pa, p, floor=2e-4):
    n = 256
    Fh, Fa = np.fft.rfft(ph, n=n, axis=-1), np.fft.rfft(pa, n=n, axis=-1)
    tot = np.fft.irfft(Fh * Fa, n=n, axis=-1)[..., :TN]
    mar = np.fft.irfft(Fh * np.conj(Fa), n=n, axis=-1)
    margin = np.concatenate([mar[..., -MOFF:], mar[..., :MOFF + 1]], axis=-1)
    tot = np.einsum("gzk,z->gk", np.maximum(tot, 0), DS.GH_W)
    margin = np.einsum("gzk,z->gk", np.maximum(margin, 0), DS.GH_W)
    margin /= margin.sum(1, keepdims=True); tot /= tot.sum(1, keepdims=True)
    return (1 - floor) * margin + floor / TN, (1 - floor) * tot + floor / TN


def keynumber_reweight(pm_train, y_train, pm):
    """Empirical/predicted ratio per integer margin (train), smoothed over |m| > 25, applied to a Gaussian pmf."""
    cnt = np.bincount(np.clip(y_train + MOFF, 0, TN - 1), minlength=TN) + 0.5
    exp_ = pm_train.sum(0) + 0.5
    r = cnt / cnt.sum() / (exp_ / exp_.sum())
    far = np.abs(np.arange(TN) - MOFF) > 28
    r[far] = 1.0
    out = pm * r[None, :]
    return out / out.sum(1, keepdims=True)


def summarize(y_m, y_t, pm, pt):
    """Per-game score arrays: win log loss (non-ties; NaN for ties), margin ls/crps, total ls/crps."""
    ls_m, cr_m = DS.score_discrete(y_m, pm, MOFF)
    ls_t, cr_t = DS.score_discrete(y_t, pt, 0)
    pos = pm[:, MOFF + 1:].sum(1)
    neg = pm[:, :MOFF].sum(1)
    pw = pos / (pos + neg)
    win = (y_m > 0).astype(float)
    ll = np.where(y_m == 0, np.nan, M.log_loss_each(win, pw))
    return pd.DataFrame({"p_win": pw, "ll": ll, "ls_m": ls_m, "crps_m": cr_m, "ls_t": ls_t, "crps_t": cr_t,
                         "mean_m": (pm * (np.arange(TN) - MOFF)).sum(1), "mean_t": (pt * np.arange(TN)).sum(1)})


def boot(diff, clusters, n=4000):
    ok = ~np.isnan(diff)
    return M.paired_bootstrap(np.asarray(diff)[ok], np.asarray(clusters)[ok], n_boot=n)
