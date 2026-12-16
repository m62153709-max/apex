"""Dependence machinery: randomized PIT from 39 quantiles, bivariate normal CDF, Gaussian / mixture copula cells, energy score."""
import numpy as np
from scipy.special import ndtr, ndtri

LV = 0.025 * np.arange(1, 40)
GL_X, GL_W = np.polynomial.legendre.leggauss(80)


def pit(y, q, rng):
    """Randomised PIT of y under quantile function given by 39 knots q (n,39)."""
    n_lt = (q < y[:, None]).sum(1)
    n_le = (q <= y[:, None]).sum(1)
    u = np.empty(len(y))
    tie = n_le > n_lt
    lo = 0.025 * n_lt
    hi = 0.025 * (n_le + 1)
    u[tie] = lo[tie] + (hi[tie] - lo[tie]) * rng.random(tie.sum())
    nt = ~tie
    n = n_lt[nt]
    qq = q[nt]
    yy = y[nt]
    i0 = np.clip(n - 1, 0, 38)
    i1 = np.clip(n, 0, 38)
    a, b = qq[np.arange(len(n)), i0], qq[np.arange(len(n)), i1]
    t = np.where(b > a, (yy - a) / np.maximum(b - a, 1e-12), 0.5)
    uu = 0.025 * (n + np.clip(t, 0, 1))
    uu = np.where(n == 0, 0.025 * rng.random(len(n)), uu)
    uu = np.where(n == 39, 0.975 + 0.025 * rng.random(len(n)), uu)
    u[nt] = uu
    return np.clip(u, 1e-6, 1 - 1e-6)


def qfun(q, u):
    """Quantile at probability u (n,) from knots q (n,39); linear in between, linear tail extension one level step."""
    lv = np.r_[0.0, LV, 1.0]
    lo = q[:, 0] - (q[:, 1] - q[:, 0])
    hi = q[:, -1] + (q[:, -1] - q[:, -2])
    ext = np.column_stack([lo, q, hi])
    pos = u * 40
    i = np.clip(np.floor(pos).astype(int), 0, 39)
    f = pos - i
    r = np.arange(len(u))
    return ext[r, i] * (1 - f) + ext[r, i + 1] * f


def bvn_cdf(a, b, rho):
    """P(Z1<a, Z2<b), standard bivariate normal, vectorised (Gauss-Legendre over z1 in [-8, a])."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    a = np.clip(a, -8, 8)
    out = np.zeros(a.shape)
    s = np.sqrt(max(1 - rho ** 2, 1e-9))
    half = (a + 8) / 2
    mid = (a - 8) / 2
    x = mid[..., None] + half[..., None] * GL_X
    f = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi) * ndtr((b[..., None] - rho * x) / s)
    return (f * GL_W).sum(-1) * half


def cell_table(rho, k=4):
    """k x k rectangle probabilities of the Gaussian copula with correlation rho (PIT grid k)."""
    e = np.r_[-8.0, ndtri(np.arange(1, k) / k), 8.0]
    F = np.array([[bvn_cdf(e[i], e[j], rho) for j in range(k + 1)] for i in range(k + 1)])
    P = F[1:, 1:] - F[:-1, 1:] - F[1:, :-1] + F[:-1, :-1]
    P = np.clip(P, 1e-6, None)
    return (P / P.sum()).ravel()


RHOS = np.round(np.arange(-0.90, 0.901, 0.02), 2)
_T = {}


def tables():
    if "t" not in _T:
        _T["t"] = np.stack([cell_table(r) for r in RHOS])       # (R,16)
    return _T["t"]


def cell_of(u, v, k=4):
    return np.minimum((u * k).astype(int), k - 1) * k + np.minimum((v * k).astype(int), k - 1)


def fit_gc(cells):
    T = tables()
    cnt = np.bincount(cells, minlength=16)
    ll = (np.log(T) * cnt[None, :]).sum(1)
    return float(RHOS[np.argmax(ll)])


def fit_mix(cells):
    T = tables()
    L = np.log(T)
    cnt = np.bincount(cells, minlength=16).astype(float)
    step = 5                                    # coarse rho grid 0.1
    idx = np.arange(0, len(RHOS), step)
    best = (-1e18, None)
    for w in (0.2, 0.35, 0.5, 0.65, 0.8):
        for i in idx:
            for j in idx:
                if j <= i:
                    continue
                p = w * T[i] + (1 - w) * T[j]
                ll = (np.log(p) * cnt).sum()
                if ll > best[0]:
                    best = (ll, (w, float(RHOS[i]), float(RHOS[j])))
    return best[1]


def cell_logscore(cells, kind, par):
    T = tables()
    if kind == "ind":
        p = np.full(16, 1 / 16)
    elif kind == "gc":
        p = T[int(np.argmin(np.abs(RHOS - par)))]
    else:
        w, r1, r2 = par
        p = w * T[int(np.argmin(np.abs(RHOS - r1)))] + (1 - w) * T[int(np.argmin(np.abs(RHOS - r2)))]
    return -np.log(p[cells])


def energy(qx, qy, x, y, sx, sy, kind, par, rng, S=48, chunk=4000):
    """Energy score of the standardised bivariate predictive from copula `kind` + marginal quantile functions."""
    n = len(x)
    out = np.empty(n)
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(n, s0 + chunk))
        m = sl.stop - sl.start
        a = rng.standard_normal((m, S))
        b = rng.standard_normal((m, S))
        if kind == "ind":
            z1, z2 = a, b
        elif kind == "gc":
            z1, z2 = a, par * a + np.sqrt(1 - par ** 2) * b
        else:
            w, r1, r2 = par
            comp = rng.random((m, S)) < w
            rho = np.where(comp, r1, r2)
            z1, z2 = a, rho * a + np.sqrt(1 - rho ** 2) * b
        u1, u2 = ndtr(z1), ndtr(z2)
        X1 = np.stack([qfun(qx[sl], u1[:, j]) for j in range(S)], 1) / sx
        X2 = np.stack([qfun(qy[sl], u2[:, j]) for j in range(S)], 1) / sy
        d1 = np.sqrt((X1 - x[sl, None] / sx) ** 2 + (X2 - y[sl, None] / sy) ** 2).mean(1)
        dx1 = X1[:, :, None] - X1[:, None, :]
        dx2 = X2[:, :, None] - X2[:, None, :]
        d2 = np.sqrt(dx1 ** 2 + dx2 ** 2).sum((1, 2)) / (S * (S - 1))
        out[sl] = d1 - 0.5 * d2
    return out
