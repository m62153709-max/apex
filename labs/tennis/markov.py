"""Point -> game -> tiebreak -> set -> match Markov chain under iid points (Barnett & Clarke 2005).

pa / pb = probability that player A / B wins a point on their own serve.
"""
from functools import lru_cache
import numpy as np


def game(p: float) -> float:
    q = 1 - p
    return p**4 * (1 + 4 * q + 10 * q**2) + 20 * p**3 * q**3 * p**2 / (p**2 + q**2)


def tiebreak(pa: float, pb: float, target: int = 7) -> float:
    """P(A wins the tiebreak) with A serving the first point (serve order A BB AA BB ...)."""
    @lru_cache(maxsize=None)
    def f(i, j):
        if i >= target and i - j >= 2:
            return 1.0
        if j >= target and j - i >= 2:
            return 0.0
        if i == j and i >= target - 1:  # deuce: each pair has one point on each serve
            w, l = pa * (1 - pb), (1 - pa) * pb
            return w / (w + l)
        a_serves = ((i + j + 1) // 2) % 2 == 0
        p = pa if a_serves else 1 - pb
        return p * f(i + 1, j) + (1 - p) * f(i, j + 1)
    return f(0, 0)


def set_dist(pa: float, pb: float, a_first: bool, tb_target: int = 7) -> dict:
    """{(a_won_set, games_in_set): prob} given who serves the first game."""
    ha, hb = game(pa), game(pb)
    out, frontier = {}, {(0, 0): 1.0}
    while frontier:
        nxt = {}
        for (i, j), pr in frontier.items():
            if (i == 6 and j <= 4) or (j == 6 and i <= 4) or i == 7 or j == 7:
                out[(i > j, i + j)] = out.get((i > j, i + j), 0.0) + pr
                continue
            a_serves = a_first == ((i + j) % 2 == 0)
            if i == 6 and j == 6:
                t = tiebreak(pa, pb, tb_target) if a_serves else 1 - tiebreak(pb, pa, tb_target)
                for won, w in ((True, t), (False, 1 - t)):
                    out[(won, 13)] = out.get((won, 13), 0.0) + pr * w
                continue
            w = ha if a_serves else 1 - hb
            nxt[(i + 1, j)] = nxt.get((i + 1, j), 0.0) + pr * w
            nxt[(i, j + 1)] = nxt.get((i, j + 1), 0.0) + pr * (1 - w)
        frontier = nxt
    return out


@lru_cache(maxsize=200_000)
def match_dist(pa: float, pb: float, best_of: int = 3, final_tb: int = 7):
    """(p_match_A, p_deciding_set, games_pmf ndarray). First server is a fair coin toss."""
    need = best_of // 2 + 1
    cache = {}

    def sd(a_first, tb):
        if (a_first, tb) not in cache:
            cache[(a_first, tb)] = set_dist(pa, pb, a_first, tb)
        return cache[(a_first, tb)]

    size = 13 * best_of + 1
    pmf = np.zeros(size)
    p_a = p_dec = 0.0
    states = {}  # (sets_a, sets_b, a_serves_first) -> games pmf
    for first in (True, False):
        v = np.zeros(size)
        v[0] = 0.5
        states[(0, 0, first)] = v
    for played in range(best_of):
        nxt = {}
        for (sa, sb, first), v in states.items():
            deciding = sa == need - 1 and sb == need - 1
            for (won, g), pr in sd(first, final_tb if deciding else 7).items():
                nv = np.zeros(size)
                nv[g:] = v[:size - g] * pr
                na, nb = sa + won, sb + (not won)
                if na == need or nb == need:
                    pmf += nv
                    mass = nv.sum()
                    p_a += mass if na == need else 0.0
                    p_dec += mass if na + nb == best_of else 0.0
                else:
                    key = (na, nb, first ^ (g % 2 == 1))
                    nxt[key] = nxt[key] + nv if key in nxt else nv
        states = nxt
    pmf.setflags(write=False)
    return float(p_a), float(p_dec), pmf


def simulate(pa: float, pb: float, best_of: int, n: int, seed: int, final_tb: int = 7):
    """Point-by-point Monte Carlo, written independently of the analytic recursion (for verification)."""
    rng = np.random.default_rng(seed)
    need = best_of // 2 + 1
    wins = dec = 0
    games = np.empty(n, int)
    for k in range(n):
        server = int(rng.integers(2))  # 0 = A
        sets, total = [0, 0], 0
        while max(sets) < need:
            g = [0, 0]
            while True:
                if g == [6, 6]:
                    target = final_tb if sets == [need - 1, need - 1] else 7
                    pts, s, played = [0, 0], server, 0
                    while not (max(pts) >= target and abs(pts[0] - pts[1]) >= 2):
                        w = s if rng.random() < (pa if s == 0 else pb) else 1 - s
                        pts[w] += 1
                        played += 1
                        if played % 2 == 1:
                            s = 1 - s
                    g[0 if pts[0] > pts[1] else 1] += 1
                else:
                    pts = [0, 0]
                    while not (max(pts) >= 4 and abs(pts[0] - pts[1]) >= 2):
                        w = server if rng.random() < (pa if server == 0 else pb) else 1 - server
                        pts[w] += 1
                    g[0 if pts[0] > pts[1] else 1] += 1
                server = 1 - server
                total += 1
                if (max(g) >= 6 and abs(g[0] - g[1]) >= 2) or max(g) == 7:
                    break
            sets[0 if g[0] > g[1] else 1] += 1
        wins += sets[0] == need
        dec += sum(sets) == best_of
        games[k] = total
    return wins / n, dec / n, games
