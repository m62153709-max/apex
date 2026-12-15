"""Phase II state models.

 * margin Elo: games-margin-aware overall + surface Elo with idle regression (strong baseline);
 * state-space serve/return filter on the logit of serve points won, with a mean AND variance per skill,
   random-walk drift between matches, a tournament (court speed) effect and match-day noise;
 * pre-computed point->match tables and quadrature over the predictive uncertainty.
Every pre-match value is read before the state is updated with that match.
"""
import math
import re

import numpy as np
import pandas as pd

from apex import PROCESSED
from labs.tennis import common as C
from labs.tennis.markov import match_dist

DIR = PROCESSED / "tennis"
SPOW = 0.4


def matches(tour):
    d = C.load(tour)
    return d[d.w != d.l].reset_index(drop=True)


# ------------------------------------------------------------------ margin Elo
def game_share(score):
    a = b = 0
    for x, y in re.findall(r"(?<!\[)\b(\d+)-(\d+)", str(score)):
        a, b = a + int(x), b + int(y)
    return (a + 1) / (a + b + 2)


class MarginElo:
    def __init__(self, c, mov, idle, smult):
        self.c, self.mov, self.idle, self.smult = c, mov, idle, smult
        self.o, self.s, self.n, self.ns, self.last = {}, {}, {}, {}, {}

    def rating(self, p, day):
        r = self.o.get(p, 1500.0)
        if p in self.last and day - self.last[p] > 90:
            r = 1500 + self.idle * (r - 1500)
        return r

    def diffs(self, a, b, surf, day):
        return (self.rating(a, day) - self.rating(b, day),
                self.s.get((a, surf), 1500.0) - self.s.get((b, surf), 1500.0))

    def update(self, w, l, surf, day, share):
        for p in (w, l):
            self.o[p] = self.rating(p, day)
            self.last[p] = day
        m = max(1 + self.mov * (share - 0.6) * 4, 0.3)
        for r, n, kw, kl, k in ((self.o, self.n, w, l, self.c), (self.s, self.ns, (w, surf), (l, surf),
                                                                 self.c * self.smult)):
            e = 1 - 1 / (1 + 10 ** (-(r.get(kw, 1500.0) - r.get(kl, 1500.0)) / 400))
            r[kw] = r.get(kw, 1500.0) + k * m * e / (n.get(kw, 0) + 5) ** SPOW
            r[kl] = r.get(kl, 1500.0) - k * m * e / (n.get(kl, 0) + 5) ** SPOW
            n[kw] = n.get(kw, 0) + 1
            n[kl] = n.get(kl, 0) + 1


def run_elo(d, params):
    """Pre-match [overall diff, surface diff] for player A (alphabetically first), in units of Elo logits."""
    e = MarginElo(**params)
    out = np.zeros((len(d), 2))
    share = [game_share(x) for x in d.score]
    for i, (w, l, surf, date) in enumerate(zip(d.w, d.l, d.surface, d.date)):
        a, b = sorted((w, l))
        day = date.toordinal()
        out[i] = e.diffs(a, b, surf, day)
        e.update(w, l, surf, day, share[i])
    return out / 173.7178, e


# ------------------------------------------------------------------ state-space serve / return
def tname(x):
    return C.norm(x)


def logit(p):
    return math.log(p / (1 - p))


def expit(x):
    return 1 / (1 + math.exp(-x))


class ServeReturnSS:
    """Diagonal Kalman filter. eta = base[surface] + serve_A - return_B + court, all on the logit scale."""

    def __init__(self, v0, vsurf, q, tau2, vcourt, entry):
        self.v0, self.vsurf, self.q, self.tau2, self.vcourt, self.entry = v0, vsurf, q, tau2, vcourt, entry
        self.st = {}
        self.base = {}

    def get(self, key, day, v0, q, m0=0.0):
        s = self.st.get(key)
        if s is None:
            return m0, v0
        return s[0], min(s[1] + q * max(day - s[2], 0), v0)

    def comps(self, server, returner, surf, court, day):
        """[(key, sign, mean, var)]."""
        sv, q, e = self.vsurf, self.q, self.entry
        out = [(("s", server), 1, *self.get(("s", server), day, self.v0, q, -e)),
               (("r", returner), -1, *self.get(("r", returner), day, self.v0, q, -e)),
               (("s", server, surf), 1, *self.get(("s", server, surf), day, sv, q * sv / self.v0)),
               (("r", returner, surf), -1, *self.get(("r", returner, surf), day, sv, q * sv / self.v0))]
        if court is not None:
            out.append((("c", court), 1, *self.get(("c", court), day, self.vcourt, self.vcourt / 3000)))
        return out

    def base_of(self, surf):
        return self.base.get(surf, {"Hard": 0.50, "Clay": 0.42, "Grass": 0.60, "Carpet": 0.58}[surf])

    def predict(self, a, b, surf, court, day):
        """(eta_a, eta_b, var_a, var_b, cov) for the two servers, match-day noise included in the variances."""
        ca, cb = self.comps(a, b, surf, court, day), self.comps(b, a, surf, court, day)
        base = self.base_of(surf)
        cov = ca[4][3] if court is not None else 0.0
        return (base + sum(x[1] * x[2] for x in ca), base + sum(x[1] * x[2] for x in cb),
                sum(x[3] for x in ca) + self.tau2, sum(x[3] for x in cb) + self.tau2, cov)

    def update(self, server, returner, surf, court, day, won, n):
        """One serve observation. Returns the predictive Gaussian log density of the observed logit."""
        c = self.comps(server, returner, surf, court, day)
        base = self.base_of(surf)
        eta = base + sum(x[1] * x[2] for x in c)
        p = expit(eta)
        z = logit((won + 0.5) / (n + 1))
        noise = 1 / ((n + 1) * p * (1 - p)) + self.tau2
        s = sum(x[3] for x in c) + noise
        err = z - eta
        for key, sign, m, v in c:
            self.st[key] = (m + sign * v / s * err, v * (1 - v / s), day)
        self.base[surf] = base + 0.002 * err
        return -0.5 * (math.log(2 * math.pi * s) + err * err / s)


SS_GRID = {"v0": (0.003, 0.005, 0.01, 0.02, 0.04, 0.08), "vsurf": (0.0001, 0.0003, 0.001, 0.004, 0.012), "q": (3e-6, 1e-5, 3e-5, 1e-4),
           "tau2": (0.003, 0.01, 0.025, 0.05, 0.1), "vcourt": (0.001, 0.005, 0.015), "entry": (0.0, 0.05, 0.1, 0.2)}


def ss_rows(d):
    rows = []
    for m in d[["w", "l", "surface", "tourney_name", "date", "season", "w_svpt", "w_1stWon", "w_2ndWon",
                "l_svpt", "l_1stWon", "l_2ndWon"]].itertuples(index=False):
        rows.append((m.w, m.l, m.surface, tname(m.tourney_name), m.date.toordinal(), m.season, C.serve_obs(m)))
    return rows


def tune_ss(rows):
    """Coordinate search on the 2021-2023 predictive log likelihood of observed serve performance."""
    def score(p):
        f = ServeReturnSS(**p)
        tot = k = 0
        for w, l, surf, court, day, season, obs in rows:
            if season > 2023:
                break
            for srv, ret, won, n in obs:
                ll = f.update(srv, ret, surf, court, day, won, n)
                if season >= 2021:
                    tot += ll
                    k += 1
        return tot / k

    cur = {"v0": 0.02, "vsurf": 0.004, "q": 1e-5, "tau2": 0.01, "vcourt": 0.005, "entry": 0.05}
    best = score(cur)
    for _ in range(3):
        changed = False
        for name, grid in SS_GRID.items():
            for v in grid:
                if v == cur[name]:
                    continue
                s = score({**cur, name: v})
                if s > best + 1e-6:
                    best, cur, changed = s, {**cur, name: v}, True
        if not changed:
            break
    return cur, best


def run_ss(rows, params, court=True):
    f = ServeReturnSS(**params)
    out = np.zeros((len(rows), 5))
    for i, (w, l, surf, c, day, season, obs) in enumerate(rows):
        a, b = sorted((w, l))
        c = c if court else None
        out[i] = f.predict(a, b, surf, c, day)
        for srv, ret, won, n in obs:
            f.update(srv, ret, surf, c, day, won, n)
    return out, f


# ------------------------------------------------------------------ point -> match tables
LO, STEP, NG = 0.30, 0.01, 61
KEYS = ((3, 7), (3, 10), (5, 7), (5, 10))
K = 66


def tables():
    """T[key][i, j] = [p_match_A, p_deciding, games pmf(0..65)] at serve-point probabilities grid i, j."""
    path = DIR / "phase2_grid.npz"
    if path.exists():
        z = np.load(path)
        return z["t"]
    g = np.round(LO + STEP * np.arange(NG), 2)
    t = np.zeros((len(KEYS), NG, NG, 2 + K))
    for k, (bo, tb) in enumerate(KEYS):
        for i in range(NG):
            for j in range(NG):
                pa, pd_, pmf = match_dist.__wrapped__(float(g[i]), float(g[j]), bo, tb)
                t[k, i, j, 0], t[k, i, j, 1] = pa, pd_
                t[k, i, j, 2:2 + len(pmf)] = pmf
    DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=t)
    return t


def final_tb(level, season, bo):
    return 10 if level == "G" and season >= 2022 else 7


def key_index(bo, level, season):
    return np.array([KEYS.index((int(b), final_tb(lv, s, b))) for b, lv, s in zip(bo, level, season)])


def nodes(pred, c_gap, c_level, order=7):
    """Gauss-Hermite nodes of (pa, pb) over the predictive uncertainty. pred: (n,5). -> (pa, pb, weights)."""
    x, w = np.polynomial.hermite_e.hermegauss(order)
    w = w / w.sum()
    x1, x2 = (v.ravel() for v in np.meshgrid(x, x, indexing="ij"))
    ww = np.outer(w, w).ravel()
    ea, eb, va, vb, cov = pred.T
    l11 = np.sqrt(va)
    l21 = cov / l11
    l22 = np.sqrt(np.maximum(vb - l21 ** 2, 1e-12))
    da = l11[:, None] * x1
    db = l21[:, None] * x1 + l22[:, None] * x2
    gap, level = (da - db) * math.sqrt(c_gap), (da + db) * math.sqrt(c_level)
    return ea[:, None] + (gap + level) / 2, eb[:, None] + (level - gap) / 2, ww


def interp_weights(eta):
    p = np.clip(1 / (1 + np.exp(-eta)), LO, LO + STEP * (NG - 1) - 1e-9)
    t = (p - LO) / STEP
    i = np.minimum(t.astype(np.int32), NG - 2)
    return i, t - i


def integrate(T, key, etaa, etab, w, cols):
    """Weighted bilinear interpolation of table columns. etaa, etab: (n, m). -> (n, len(cols))."""
    i, u = interp_weights(etaa)
    j, v = interp_weights(etab)
    k = key[:, None]
    out = np.zeros((len(key), len(cols)))
    for di, dj, wt in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
        ww = wt * w
        for c, col in enumerate(cols):
            out[:, c] += (T[..., col][k, i + di, j + dj] * ww).sum(1)
    return out


def match_prob(T, key, pred, c_gap, c_level, order=7, chunk=4000):
    out = []
    for s in range(0, len(key), chunk):
        a, b, w = nodes(pred[s:s + chunk], c_gap, c_level, order)
        out.append(integrate(T, key[s:s + chunk], a, b, w, (0,))[:, 0])
    return np.concatenate(out)


def distributions(T, key, pred, c_gap, c_level, order=7, shift=None, chunk=1000):
    """(p_match, p_deciding, games pmf) per row; shift moves eta_a up and eta_b down."""
    pm, pdec, pmf = [], [], []
    for s in range(0, len(key), chunk):
        a, b, w = nodes(pred[s:s + chunk], c_gap, c_level, order)
        if shift is not None:
            a, b = a + shift[s:s + chunk, None], b - shift[s:s + chunk, None]
        i, u = interp_weights(a)
        j, v = interp_weights(b)
        k = key[s:s + chunk][:, None]
        acc = 0
        for di, dj, wt in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
            acc = acc + np.einsum("nm,nmc->nc", wt * w, T[k, i + di, j + dj])
        pm.append(acc[:, 0])
        pdec.append(acc[:, 1])
        g = acc[:, 2:]
        pmf.append(g / g.sum(1, keepdims=True))
    return np.concatenate(pm), np.concatenate(pdec), np.concatenate(pmf)


def anchor_shift(T, key, pred, target, c_gap, c_level, chunk=1000):
    """Logit shift of the serve gap at which the integrated match probability equals `target`."""
    deltas = np.linspace(-1.2, 1.2, 49)
    out = []
    for s in range(0, len(key), chunk):
        a, b, w = nodes(pred[s:s + chunk], c_gap, c_level, 5)
        curve = np.stack([integrate(T, key[s:s + chunk], a + d, b - d, w, (0,))[:, 0] for d in deltas], 1)
        out.extend(np.interp(t, np.maximum.accumulate(c), deltas) for t, c in zip(target[s:s + chunk], curve))
    return np.array(out)
