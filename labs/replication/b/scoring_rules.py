"""LIT-007: Wheatcroft (2019), ranked probability score vs Brier vs ignorance.
run: uv run python -m labs.replication.b.scoring_rules
"""
import numpy as np
import pandas as pd

from apex import RAW, SEED
from labs.replication.b.common import dump

# Constantinou & Fenton's five pairs (alpha, beta) as reproduced in the paper's Table 1
PAIRS = {1: ([1, 0, 0], [.9, .1, 0]), 2: ([.8, .1, .1], [.5, .25, .25]), 3: ([.35, .3, .35], [.6, .3, .1]),
         4: ([.6, .25, .15], [.6, .15, .25]), 5: ([.57, .33, .1], [.6, .2, .2])}
RULES = ["ign", "brier", "rps"]


def scores(p, y):
    """p (..., 3), y outcome index (...)."""
    o = np.eye(3)[y]
    with np.errstate(divide="ignore"):
        ign = -np.log2(np.take_along_axis(p, y[..., None], -1)[..., 0])
    return {"ign": ign, "brier": ((p - o) ** 2).sum(-1),
            "rps": ((np.cumsum(p, -1) - np.cumsum(o, -1))[..., :2] ** 2).sum(-1)}


def draw(rng, p):
    return np.minimum((rng.random(p.shape[:-1])[..., None] > np.cumsum(p, -1)).sum(-1), 2)


def select(perf, imp):
    """P(perfect system has the strictly lower mean score); ties count one half."""
    a, b = perf.sum(-1), imp.sum(-1)
    tie = np.isclose(a, b)
    return (a < b) & ~tie, tie


def experiment_one(rng, reps=100_000):
    out = {}
    for m, (al, be) in PAIRS.items():
        P = np.array([al, be], float)
        out[m] = {}
        for n in [1, 4, 8, 16, 32, 64, 128]:
            which = rng.integers(0, 2, (reps, n))
            truth, other = P[which], P[1 - which]
            y = draw(rng, truth)
            s, t = scores(truth, y), scores(other, y)
            out[m][n] = {}
            for r in RULES:
                win, tie = select(s[r], t[r])
                out[m][n][r] = float(win.mean() + .5 * tie.mean())
    return out


def odds_pool(years):
    frames = []
    for a in years:
        for div in ["E0", "E1", "E2", "E3", "EC"]:
            d = pd.read_csv(RAW / "soccer" / "footballdata" / f"{div}_{a:02d}{a+1:02d}.csv",
                            encoding="latin-1", on_bad_lines="skip")
            pre = "BbMx" if "BbMxH" in d else "Max"
            frames.append(d[[pre + "H", pre + "D", pre + "A"]].set_axis(list("HDA"), axis=1))
    o = pd.concat(frames).dropna()
    o = o[(o > 1).all(axis=1)].to_numpy(float)
    inv = 1 / o
    return inv / inv.sum(1, keepdims=True)


def experiment_two(rng, pool, reps=4000, m_alt=400):
    out = {"n_matches": len(pool)}
    for delta in [.01, .025, .05, .1]:
        # for a random subset of "true" forecasts, list alternatives within mean absolute distance delta
        base = rng.choice(len(pool), 6000, replace=False)
        cand = []
        for i in base:
            eps = np.abs(pool - pool[i]).mean(1)
            j = np.flatnonzero((eps < delta) & (np.arange(len(pool)) != i))
            if len(j):
                cand.append((i, rng.choice(j, m_alt)))
        ti = np.array([c[0] for c in cand])
        alts = np.stack([c[1] for c in cand])
        res = {}
        for n in [2 ** k for k in range(2, 13, 2)]:
            k = rng.integers(0, len(ti), (reps, n))
            truth = pool[ti[k]]
            imp = pool[alts[k, rng.integers(0, m_alt, (reps, n))]]
            y = draw(rng, truth)
            s, t = scores(truth, y), scores(imp, y)
            v = {}
            for r in RULES:
                win, tie = select(s[r], t[r])
                v[r] = win + .5 * tie
            res[n] = {r: float(v[r].mean()) for r in RULES}
            for a, b in [("ign", "rps"), ("ign", "brier"), ("brier", "rps")]:
                diff = v[a].astype(float) - v[b]
                se = diff.std(ddof=1) / np.sqrt(reps)
                res[n][f"{a}-{b}"] = [float(diff.mean()), float(diff.mean() - 1.96 * se),
                                      float(diff.mean() + 1.96 * se)]
        out[delta] = res
    return out


def main():
    rng = np.random.default_rng(SEED)
    dump("wheatcroft", {"experiment1": experiment_one(rng),
                        "experiment2_2005_2019": experiment_two(rng, odds_pool(range(5, 19))),
                        "experiment2_2019_2026": experiment_two(rng, odds_pool(range(19, 26)))})


if __name__ == "__main__":
    main()
