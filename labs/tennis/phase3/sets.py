"""Set-score distribution under the iid point chain (Barnett-Clarke): categories from player A's view.

columns: 0 p(A wins match), then A wins with the opponent taking 0/1/2 sets, then B wins with A taking 0/1/2 sets.
(best-of-3 uses loser sets 0/1; best-of-5 uses 0/1/2.)
"""
import numpy as np

from labs.tennis.markov import set_dist
from labs.tennis.phase2 import model as P

CATS = ["A_0", "A_1", "A_2", "B_0", "B_1", "B_2"]


def match_scores(pa, pb, best_of, final_tb):
    need = best_of // 2 + 1
    cache = {}

    def sd(first, tb):
        if (first, tb) not in cache:
            cache[(first, tb)] = set_dist(pa, pb, first, tb)
        return cache[(first, tb)]

    res = np.zeros(7)
    states = {(0, 0, True): 0.5, (0, 0, False): 0.5}
    for _ in range(best_of):
        nxt = {}
        for (sa, sb, first), pr in states.items():
            deciding = sa == need - 1 and sb == need - 1
            for (won, g), q in sd(first, final_tb if deciding else 7).items():
                na, nb = sa + won, sb + (not won)
                mass = pr * q
                if na == need:
                    res[1 + nb] += mass
                    res[0] += mass
                elif nb == need:
                    res[4 + na] += mass
                else:
                    k = (na, nb, first ^ (g % 2 == 1))
                    nxt[k] = nxt.get(k, 0.0) + mass
        states = nxt
    return res


def table():
    path = P.DIR / "phase3_sets_grid.npz"
    if path.exists():
        return np.load(path)["t"]
    g = np.round(P.LO + P.STEP * np.arange(P.NG), 2)
    t = np.zeros((len(P.KEYS), P.NG, P.NG, 7))
    for k, (bo, tb) in enumerate(P.KEYS):
        for i in range(P.NG):
            for j in range(P.NG):
                t[k, i, j] = match_scores(float(g[i]), float(g[j]), bo, tb)
    np.savez_compressed(path, t=t)
    return t
