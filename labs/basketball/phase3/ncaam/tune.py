"""Hyper-parameter search (identical protocol for every engine): random search then local perturbation, objective =
rolling-origin validation log loss, seasons 2017..2022, logistic map [signal, neutral] refit on seasons 2013..s-1.
No season after 2022 is ever touched here (runs are truncated at 2022). All trials are logged (n_variants_tried)."""
import json
import sys
import numpy as np
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from apex.metrics import log_loss
from labs.basketball.phase3.ncaam import data as D, kf, elo2

_G = None


def _games():
    global _G
    if _G is None:
        g = D.games()
        _G = g[g.season <= 2022].reset_index(drop=True)
    return _G


def objective_from_signal(g, sig):
    d = g.assign(sig=sig)
    d = d[d.completed & d.eligible]
    ls = []
    for s in range(D.TUNE_FROM, 2023):
        tr, te = d[(d.season >= 2013) & (d.season < s)], d[d.season == s]
        X = lambda z: np.column_stack([z.sig.to_numpy(float), z.neutral_i.to_numpy(float)])
        m = LogisticRegression(C=1e6, max_iter=500).fit(X(tr), tr.y)
        ls.append(log_loss(te.y.to_numpy(float), np.clip(m.predict_proba(X(te))[:, 1], 1e-6, 1 - 1e-6)) * len(te))
    n = int(((d.season >= D.TUNE_FROM)).sum())
    return float(sum(ls) / n)


def eval_kf(P):
    g = _games()
    try:
        r = kf.run(g, P, until_season=2022)
        return objective_from_signal(g, r.mu.to_numpy())
    except Exception as e:   # numerical failure -> bad score
        return 9.0


def eval_elo(P):
    g = _games()
    r = elo2.run(g, P, until_season=2022)
    return objective_from_signal(g, r.elo.to_numpy())


SPACES = {
    "kf": {"rho": ("u", 0.4, 1.0), "tau_u": ("l", 0.5, 6), "tau_c": ("l", 0.3, 5), "q": ("l", 1e-4, 0.05),
           "q_h": ("l", 1e-5, 1e-3), "sig": ("u", 8, 14), "sig_gap": ("u", 0, 0.3), "clip": ("u", 12, 60),
           "new_off": ("u", 0, 15), "v_new": ("l", 9, 200)},
    "elo": {"k": ("l", 10, 60), "k0": ("u", 0, 150), "hca": ("u", 20, 100), "f_n": ("u", 0, 1), "carry": ("u", 0.3, 0.95),
            "new": ("u", 0, 300), "cap": ("u", 10, 60), "beta": ("u", 0.4, 1.2), "c0": ("u", 0, 10), "kn": ("u", 0.5, 2.0)},
}
FNS = {"kf": eval_kf, "elo": eval_elo}


def draw(space, rng):
    return {k: float(np.exp(rng.uniform(np.log(a), np.log(b))) if t == "l" else rng.uniform(a, b)) for k, (t, a, b) in space.items()}


def perturb(space, best, rng, scale):
    out = dict(best)
    ks = list(space)
    for k in rng.choice(ks, size=rng.integers(1, 4), replace=False):
        t, a, b = space[k]
        if t == "l":
            out[k] = float(np.clip(best[k] * np.exp(rng.normal(0, scale)), a, b))
        else:
            out[k] = float(np.clip(best[k] + rng.normal(0, scale * (b - a)), a, b))
    return out


def search(name, n_rand, n_local, seed=20261215, workers=1):
    space, fn = SPACES[name], FNS[name]
    rng = np.random.default_rng(seed)
    trials = []
    with Pool(workers) as pool:
        cands = [draw(space, rng) for _ in range(n_rand)]
        for c, v in zip(cands, pool.map(fn, cands)):
            trials.append({"params": c, "obj": v})
        for rnd in range(n_local // 12):
            best = min(trials, key=lambda t: t["obj"])["params"]
            sc = 0.25 if rnd < (n_local // 12) // 2 else 0.1
            cands = [perturb(space, best, rng, sc) for _ in range(12)]
            for c, v in zip(cands, pool.map(fn, cands)):
                trials.append({"params": c, "obj": v})
            print(name, "round", rnd, min(t["obj"] for t in trials), flush=True)
            (D.P3 / f"tune_{name}.json").write_text(json.dumps(trials, indent=1))
    (D.P3 / f"tune_{name}.json").write_text(json.dumps(trials, indent=1))
    b = min(trials, key=lambda t: t["obj"])
    print(name, "best", b, "n_trials", len(trials))
    return trials


if __name__ == "__main__":
    name, nr, nl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    search(name, nr, nl)
