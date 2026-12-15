"""Strongest simple baseline: games-margin-aware overall + surface Elo, tuned with the same effort as the challenger.

Same information as the dynamic filter: rank-based entry prior, best-of-5 scale, idle regression, margin of victory.
It lacks the structure under test (uncertainty-aware prediction, surface pooling, volatility, age drift, rust, injuries).
Surface rating is a separate full rating (as in Phase II); prediction blends overall and surface differences.
"""
import math

import numpy as np

HP0 = {"c": 250.0, "mov": 1.0, "idle": 0.9, "smult": 1.2, "spow": 0.4, "w_s": 0.3, "kappa5": 1.1,
       "beta_r": 40.0, "e0": 0.0}
LAYOFF = 90


def run(A: dict, hp: dict, stop_season: int = 10 ** 9):
    n, npl = A["n"], A["nplayers"]
    r = [None] * npl; last = [0] * npl; cnt = [0] * npl
    rs = [[None] * 4 for _ in range(npl)]; cs = [[0] * 4 for _ in range(npl)]
    c, mov, idle, smult, spow, ws, k5, beta_r, e0 = (hp[k] for k in ("c", "mov", "idle", "smult", "spow", "w_s", "kappa5", "beta_r", "e0"))
    W, L, S, BO5, DAY, SH = A["w"], A["l"], A["surf"], A["bo5"], A["day"], A["share"]
    out = {k: np.zeros(n) for k in ("mu", "kap", "mu_o", "n_w", "n_l")}
    log = math.log

    def get(p, day, rank):
        if r[p] is None:
            r[p] = 1500.0 + e0 + beta_r * (4.5 - log(rank))
            last[p] = day
        if day - last[p] > LAYOFF:
            r[p] = 1500.0 + idle * (r[p] - 1500.0)
        last[p] = day
        return r[p]

    def getsurf(p, s):
        if rs[p][s] is None:
            rs[p][s] = r[p]  # surface rating starts at the player's overall rating (partial pooling at entry)
        return rs[p][s]

    for i in range(n):
        if A["season"][i] > stop_season:
            break
        w, l, s, day = W[i], L[i], S[i], DAY[i]
        rw, rl = get(w, day, A["rank_w"][i]), get(l, day, A["rank_l"][i])
        sw, sl = getsurf(w, s), getsurf(l, s)
        d_o, d_s = rw - rl, sw - sl
        out["mu"][i] = ((1 - ws) * d_o + ws * d_s) / 173.7178
        out["mu_o"][i] = d_o / 173.7178
        out["kap"][i] = k5 if BO5[i] else 1.0
        out["n_w"][i], out["n_l"][i] = cnt[w], cnt[l]
        mm = max(1 + mov * (SH[i] - 0.6) * 4, 0.3)
        for pl_w, pl_l, a, b, cc, nn in ((w, l, rw, rl, c, 0), (w, l, sw, sl, c * smult, 1)):
            e = 1 - 1 / (1 + 10 ** (-(a - b) / 400))
            for pl, sign in ((pl_w, 1.0), (pl_l, -1.0)):
                if nn == 0:
                    r[pl] += sign * cc * mm * e / (cnt[pl] + 5) ** spow
                else:
                    rs[pl][s] += sign * cc * mm * e / (cs[pl][s] + 5) ** spow
        for pl in (w, l):
            cnt[pl] += 1
            cs[pl][s] += 1
    sgn = np.where(A["a_is_w"], 1.0, -1.0)
    out["mu_A"], out["mu_o_A"] = out["mu"] * sgn, out["mu_o"] * sgn
    out["z_A"] = out["kap"] * out["mu_A"]
    out["n_min"] = np.minimum(out["n_w"], out["n_l"])
    return out
