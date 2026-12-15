"""MLB-E25 pipeline.  Stages: `tune` (validation only), `fit` (all variants; prints validation scores only),
`eval` (test scored once; needs MLB-E21).  Intermediates in data/processed/mlb_p3/e25/.
uv run python -m labs.baseball.phase3.run_e25 tune|fit|eval"""
import json
import sys
import time

import numpy as np
import pandas as pd

from labs.baseball.phase2 import data as D
from labs.baseball.phase3 import dynpa as Y

W = Y.OUT3 / "e25"
W.mkdir(parents=True, exist_ok=True)
MV = (0.05, 0.1, 0.2, 0.4, 0.7)
RR = (0.005, 0.02, 0.08, 0.2)
KAPPA = (0.0, 0.15, 0.5)
SC_NAMES = ["whiff", "chase", "ev", "hard", "barrel", "sweet", "xba", "xwoba", "velo"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def statcast_matrix(pa):
    f = W / "sc.npy"
    if f.exists():
        return np.load(f)
    from labs.baseball.phase2.rates import SC_NUM, SC_PRIOR
    sc = D.statcast_daily()
    col = {n: i for i, n in enumerate(D.SC_STATS)}
    cols = []
    for role, key in (("batter", "batter"), ("pitcher", "pitcher")):
        s = sc[sc.role == role]
        a = D.asof(s.id.to_numpy(object), s.day.to_numpy(), s[D.SC_STATS].to_numpy(), pa[key].to_numpy(object),
                   pa.day.to_numpy(), 365.0)
        for name, (num, den) in SC_NUM.items():
            if role == "batter" and name == "velo":
                continue
            prior, n = SC_PRIOR[name]
            cols.append((a[:, col[num]] + n * prior) / (a[:, col[den]] + n))
    X = np.column_stack(cols)
    tr = D.split_of(pa.season) == "train"
    X = (X - X[tr].mean(0)) / X[tr].std(0)
    np.save(f, X.astype(np.float32))
    return X.astype(np.float32)


class Ctx:
    def __init__(self):
        self.pa = Y.prep()
        self.split = D.split_of(self.pa.season)
        self.y = self.pa.cls.to_numpy()
        self.ix = Y.Index(self.pa)
        self.lg = Y.league_logit(self.pa)
        self.v0b, self.v0p = Y.base_variance(self.pa), Y.base_variance(self.pa, True)
        self.tr = self.split == "train"
        self.va = self.split == "val"
        self.sc = statcast_matrix(self.pa)


def hp_arrays(c, hp, static=False):
    mvb, mvp = np.array(hp["mv"]), np.array(hp["mv"])
    r = np.zeros(6) if static else np.array(hp["r"])
    v0b, v0p = c.v0b * mvb, c.v0p * mvp
    return v0b, v0p, r * v0b / 365.0, r * v0p / 365.0


def fixed_part(c, X, W_):
    return (X @ W_.astype(np.float32)).astype(np.float64)


def tune(c):
    out = W / "hp.json"
    X, pen, _ = Y.design(c.pa, "physics_park", sc=c.sc)
    t = time.time()
    W0 = Y.fit_fe(X, c.lg, c.y, c.tr, pen, maxiter=60)
    log("fe0", time.time() - t)
    np.save(W / "W0.npy", W0)
    off = c.lg + fixed_part(c, X, W0)
    best = {"mv": [1.0] * 6, "r": [0.08] * 6, "kappa": 0.15}
    tried = 0
    res = {}

    def run(mv, r, kappa, static=False):
        nonlocal tried
        tried += 1
        v0b, v0p, qb, qp = hp_arrays(c, {"mv": mv, "r": r}, static)
        Ab, Ap, _, _ = Y.run_filter(c.ix, off, v0b, v0p, qb, qp, kappa)
        return Y.logloss_by_class(off + Ab + Ap, c.y, c.va)

    for m in MV:
        for r in RR:
            ll, tot = run([m] * 6, [r] * 6, 0.15)
            res[(m, r)] = ll
            log("grid", m, r, round(tot, 5))
    for k in range(6):
        b = min(res, key=lambda kk: res[kk][k])
        best["mv"][k], best["r"][k] = b
    stat = {}
    for m in MV:
        ll, _ = run([m] * 6, [0.0] * 6, 0.15, static=True)
        stat[m] = ll
    best_static = [min(MV, key=lambda m: stat[m][k]) for k in range(6)]
    kap = {}
    for kp in KAPPA:
        ll, tot = run(best["mv"], best["r"], kp)
        kap[kp] = tot
        log("kappa", kp, tot)
    best["kappa"] = min(kap, key=kap.get)
    ll, tot = run(best["mv"], best["r"], best["kappa"])
    best.update(val_logscore_tuning=tot, mv_static=best_static, n_variants_tried=tried + 1 + 17 + 17, edge_note="grid1 (mv .4-2.5, r .02-.3) hit lower edges for all classes; regridded")
    json.dump(best, open(out, "w"), indent=1)
    log("tuned", best)


def fit_variant(c, name, hp, **kw):
    """kw: env, static, onesided, binary, kappa0, sc(bool), fatigue, age. Returns (n x 7) probabilities."""
    env = kw.get("env", "physics_park")
    binary, onesided, static = kw.get("binary", False), kw.get("onesided", False), kw.get("static", False)
    sc = c.sc if kw.get("sc", True) else None
    X, pen, _ = Y.design(c.pa, env, fatigue=kw.get("fatigue", True), age=kw.get("age", True),
                         tto=kw.get("fatigue", True), sc=sc)
    if binary:
        rate = np.exp(c.lg) / (1 + np.exp(c.lg).sum(1, keepdims=True))
        p0 = (1 - rate.sum(1, keepdims=True))
        lg = np.log(np.hstack([p0, rate]) / (1 - np.hstack([p0, rate])))
    else:
        lg = c.lg
    nch = lg.shape[1]
    hpl = dict(hp)
    if static:
        hpl["mv"] = hp["mv_static"]
    v0b, v0p, qb, qp = hp_arrays(c, hpl, static)
    if binary:
        ext = lambda a: np.concatenate([[a.mean()], a])
        v0b, v0p, qb, qp = ext(v0b), ext(v0p), ext(qb), ext(qp)
    kappa = kw.get("kappa", hp["kappa"])
    W0 = Y.fit_fe(X, lg, c.y, c.tr, pen, binary=binary, maxiter=50)
    off = lg + (X @ W0.astype(np.float32)).astype(np.float64)
    Ab, Ap, _, _ = Y.run_filter(c.ix, off, v0b, v0p, qb, qp, kappa, onesided=onesided, binary=binary)
    A = Ab + Ap
    W1 = Y.fit_fe(X, lg + A, c.y, c.tr, pen, binary=binary, w0=W0, maxiter=60)
    eta = lg + A + (X @ W1.astype(np.float32)).astype(np.float64)
    P = Y.probs(eta, binary).astype(np.float32)
    ll, tot = Y.logloss_by_class(eta, c.y, c.va, binary)
    log(name, "val logscore", round(tot, 5))
    np.save(W / f"P_{name}.npy", P[c.split != "train"])
    return tot


VARIANTS = {"dyn_full": {}, "no_statcast": {"sc": False}, "static": {"static": True}, "onesided": {"onesided": True},
            "binary_per_class": {"binary": True}, "no_platoon_state": {"kappa": 0.0},
            "env_parkfactor": {"env": "park_factor"}, "env_physics_only": {"env": "physics"},
            "no_fatigue_tto": {"fatigue": False}, "no_age": {"age": False}}


def fit(c):
    hp = json.load(open(W / "hp.json"))
    val = json.load(open(W / "val_scores.json")) if (W / "val_scores.json").exists() else {}
    for name, kw in VARIANTS.items():
        if (W / f"P_{name}.npy").exists():
            continue
        val[name] = fit_variant(c, name, hp, **kw)
        json.dump(val, open(W / "val_scores.json", "w"), indent=1)


if __name__ == "__main__":
    c = Ctx()
    {"tune": tune, "fit": fit}[sys.argv[1]](c) if sys.argv[1] != "eval" else None
