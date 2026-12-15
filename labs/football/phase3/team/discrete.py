"""Compound-score model for NFL points.

Team points  X = 6*N_td + sum_{i<=N_td} B_i + 3*N_fg + 2*N_sf
  N_td | Z ~ NegBin(mean = Z * (1-f) * (mu - 2 p_sf) / pTD, dispersion r)       (touchdown count)
  N_fg | Z ~ Poisson(mean = Z * f * (mu - 2 p_sf) / 3)                          (field goals made)
  N_sf ~ Bernoulli(p_sf)                                                        (safeties / other 2-pt scores)
  B_i in {0,1,2} extra point result (probs 1-x1-x2, x1, x2);  pTD = 6 + x1 + 2 x2
  f = expit(f0 + f1 (mu - 22)/5): field-goal share of non-safety points, higher for weak offences
  Z = exp(tau*eps - tau^2/2), eps~N(0,1), shared by both teams in a game (pace / game environment); 9-point Gauss-Hermite.
mu = expected points of the team from the state-space filter.  Exact discrete margin and total pmfs follow by
convolution given Z.  Estimated by maximum likelihood of observed (home, away) score pairs (train seasons only).
Why: NFL scores live on a lattice (3,6,7,10,...) so margin key numbers (3, 7, ...) carry mass a Gaussian cannot.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit

PMAX = 91
NTD, NFG = 11, 8
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(9)
GH_W = GH_W / GH_W.sum()
NAMES = ["f0", "f1", "r_td", "tau", "x1", "x2", "p_sf", "scale"]
START = dict(f0=-1.3, f1=-0.3, r_td=12.0, tau=0.12, x1=0.93, x2=0.03, p_sf=0.04, scale=1.0)


def unpack(v):
    return dict(f0=v[0], f1=v[1], r_td=float(np.exp(v[2])), tau=float(np.exp(v[3])), x1=float(expit(v[4])),
                x2=float(expit(v[5]) * 0.2), p_sf=float(expit(v[6]) * 0.2), scale=float(np.exp(v[7])))


def pack(p):
    return np.array([p["f0"], p["f1"], np.log(p["r_td"]), np.log(p["tau"]), logit(p["x1"]), logit(p["x2"] / 0.2),
                     logit(p["p_sf"] / 0.2), np.log(p["scale"])])


def compound_table(p):
    """C[n, m, pts] = P(points | n TDs, m FGs, safety-free) ."""
    b = np.array([1 - p["x1"] - p["x2"], p["x1"], p["x2"]])
    T = np.zeros((NTD, PMAX))
    cur = np.zeros(PMAX); cur[0] = 1.0
    for n in range(NTD):
        T[n] = cur
        nxt = np.zeros(PMAX)
        for e, w in enumerate(b):
            nxt[6 + e:] += w * cur[: PMAX - 6 - e]
        cur = nxt
    Cn = np.zeros((NTD, NFG, PMAX))
    for m in range(NFG):
        Cn[:, m, 3 * m:] = T[:, : PMAX - 3 * m]
    return Cn


def team_pmf(mu, p, Cn):
    """mu: (G,) expected points -> (G, Z, PMAX) conditional pmf given each Gauss-Hermite node."""
    mu = np.maximum(mu * p["scale"], 3.0)
    f = expit(p["f0"] + p["f1"] * (mu - 22) / 5)
    base = np.maximum(mu - 2 * p["p_sf"], 1.0)
    pTD = 6 + p["x1"] + 2 * p["x2"]
    Z = np.exp(p["tau"] * GH_X - 0.5 * p["tau"] ** 2)                      # (Z,)
    lt = (1 - f)[:, None] * base[:, None] / pTD * Z[None, :]               # (G,Z) TD mean
    lf = f[:, None] * base[:, None] / 3 * Z[None, :]
    n = np.arange(NTD)[None, None, :]
    r = p["r_td"]
    lg = (gammaln(n + r) - gammaln(r) - gammaln(n + 1) + r * np.log(r / (r + lt[..., None]))
          + n * np.log(np.maximum(lt[..., None], 1e-9) / (r + lt[..., None])))
    pt = np.exp(lg); pt /= pt.sum(-1, keepdims=True)
    m = np.arange(NFG)[None, None, :]
    pf = np.exp(-lf[..., None] + m * np.log(np.maximum(lf[..., None], 1e-9)) - gammaln(m + 1)); pf /= pf.sum(-1, keepdims=True)
    pm = np.einsum("gzn,gzm,nmp->gzp", pt, pf, Cn)
    s = p["p_sf"]
    out = (1 - s) * pm
    out[..., 2:] += s * pm[..., :-2]
    return out


def score_pmf(mu_h, mu_a, p, Cn=None):
    Cn = compound_table(p) if Cn is None else Cn
    return team_pmf(mu_h, p, Cn), team_pmf(mu_a, p, Cn)


def nll(v, mu_h, mu_a, hp, ap):
    p = unpack(v)
    ph, pa = score_pmf(mu_h, mu_a, p)
    L = (ph[np.arange(len(hp))[:, None], np.arange(len(GH_W))[None, :], hp[:, None]]
         * pa[np.arange(len(hp))[:, None], np.arange(len(GH_W))[None, :], ap[:, None]]) @ GH_W
    return -np.log(np.maximum(L, 1e-300)).mean()


def fit(mu_h, mu_a, hp, ap, start=START, maxiter=30):
    hp, ap = np.minimum(hp.astype(int), PMAX - 1), np.minimum(ap.astype(int), PMAX - 1)
    r = minimize(nll, pack(start), args=(mu_h, mu_a, hp, ap), method="L-BFGS-B", options={"maxiter": maxiter, "eps": 1e-3})
    return unpack(r.x), float(r.fun), r


def margin_total_pmf(mu_h, mu_a, p, floor=2e-4):
    """Exact margin pmf on -90..90 (181 bins) and total pmf on 0..180 (181 bins), mixed over Z.  A small uniform
    floor (relative mass `floor`) guards the log score against numerically impossible values (e.g. margin 1 or 2 are
    possible only by safeties); it is part of the model and applied to all scored distributions."""
    ph, pa = score_pmf(mu_h, mu_a, p)
    G = ph.shape[0]
    n = 256
    Fh, Fa = np.fft.rfft(ph, n=n, axis=-1), np.fft.rfft(pa, n=n, axis=-1)
    tot = np.fft.irfft(Fh * Fa, n=n, axis=-1)[..., :181]                      # sum
    mar = np.fft.irfft(Fh * np.conj(Fa), n=n, axis=-1)                         # circular correlation: index d -> h - a
    margin = np.concatenate([mar[..., -90:], mar[..., :91]], axis=-1)           # -90..90
    tot = np.einsum("gzk,z->gk", np.maximum(tot, 0), GH_W)
    margin = np.einsum("gzk,z->gk", np.maximum(margin, 0), GH_W)
    margin /= margin.sum(1, keepdims=True); tot /= tot.sum(1, keepdims=True)
    margin = (1 - floor) * margin + floor / margin.shape[1]
    tot = (1 - floor) * tot + floor / tot.shape[1]
    return margin, tot


MARGIN_OFF = 90


def score_discrete(y, pmf, off):
    """y integer outcome, pmf over offset grid.  Returns (log score loss, CRPS) per game."""
    idx = np.clip(y + off, 0, pmf.shape[1] - 1).astype(int)
    logs = -np.log(np.maximum(pmf[np.arange(len(y)), idx], 1e-300))
    cdf = np.cumsum(pmf, 1)
    grid = np.arange(pmf.shape[1])[None, :]
    crps = ((cdf - (grid >= idx[:, None])) ** 2).sum(1)
    return logs, crps


def gauss_pmf(mu, sd, lo, n):
    """Discretised Gaussian on integer lattice lo..lo+n-1 (continuity corrected), tails folded into end bins."""
    from scipy.stats import norm
    k = np.arange(lo, lo + n)[None, :]
    c = norm.cdf((k + 0.5 - mu[:, None]) / sd[:, None])
    pm = np.diff(np.concatenate([np.zeros((len(mu), 1)), c], 1), axis=1)
    pm[:, -1] += 1 - c[:, -1]
    return pm / pm.sum(1, keepdims=True)
