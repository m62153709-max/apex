"""Challenger learners for per-minute rates: hierarchical/opponent GLM, boosting, direct quantile boosting."""
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from xgboost import XGBRegressor

from apex import SEED
from labs.basketball.phase2 import features as F, models as M
from labs.basketball.phase2.data import STATS

RATE_CTX = ["allow_pts", "allow_reb", "allow_ast", "allow_fg3a", "allow_fg3m", "opp_pace"]
LONG = len(F.DECAYS) - 1


def rate_features(f, par):
    """Extra columns used by the boosted rate model: rates at several memories and the baseline rate."""
    cols = {}
    for s in STATS + ["use"]:
        for d in (0, 2, LONG):
            cols[f"r{d}_{s}"] = (f[f"S{d}_{s}"] / (f[f"S{d}_min"] + 1.0)).astype(np.float32)
    for s in STATS:
        d, k = par["rate"][s]
        cols[f"base_{s}"] = M.rate(f, s, d, k, par["prior"]).astype(np.float32)
    cols["mem"] = f[f"S{LONG}_min"].astype(np.float32)
    return pd.DataFrame(cols, index=f.index)


def boost_cols(extra):
    return M.MINF + RATE_CTX + list(extra) + ["mhat"]


def fit_boost(x, y, rate_base, minutes, n=320, depth=4):
    """Poisson boosting of the stat with log(baseline rate x minutes) as offset."""
    m = XGBRegressor(objective="count:poisson", n_estimators=n, max_depth=depth, learning_rate=0.03,
                     min_child_weight=100, subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, base_score=1.0,
                     n_jobs=2, random_state=SEED, tree_method="hist")
    m.fit(x, y, base_margin=np.log(np.clip(rate_base * minutes, 0.02, None)))
    return m


def boost_rate(m, x, rate_base):
    return np.clip(m.predict(x, base_margin=np.log(np.clip(rate_base, 1e-4, None))), 1e-4, 3.0)


def glm_design(f, stat, par, opponent=True):
    """log-rate adjustments to the baseline rate: long-memory and position priors (hierarchy), opponent and pace."""
    d, k = par["rate"][stat]
    base = M.rate(f, stat, d, k, par["prior"])
    long = M.rate(f, stat, LONG, 200, par["prior"])
    short = M.rate(f, stat, 0, k + 25, par["prior"])
    prior = np.asarray(par["prior"][stat])[f.pos.to_numpy(int)]
    eps = 1e-3
    cols = [np.log((long + eps) / (base + eps)), np.log((short + eps) / (base + eps)),
            np.log((prior + eps) / (base + eps)), np.log(base + eps), f.st_ew.to_numpy(float),
            np.log1p(f.n.to_numpy(float)) / 5, f.home.to_numpy(float), (f.rest.to_numpy(float) == 0)]
    if opponent:
        cols += [np.log(f[f"allow_{stat}"].to_numpy(float)), np.log(f.opp_pace.to_numpy(float) / 98.0),
                 (f.exp_pts.to_numpy(float) - 110) / 20]
    return np.column_stack(cols), base


def fit_glm(f, y, minutes, stat, par, opponent=True):
    x, base = glm_design(f, stat, par, opponent)
    off = np.clip(base * minutes, 0.02, None)
    return PoissonRegressor(alpha=1e-5, max_iter=300).fit(x, y / off, sample_weight=off)


def glm_rate(m, f, stat, par, opponent=True):
    x, base = glm_design(f, stat, par, opponent)
    return np.clip(base * m.predict(x), 1e-4, 3.0)


QLV = np.array([.01, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99])


def fit_quantile(x, y):
    m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=QLV, n_estimators=150, max_depth=4,
                     learning_rate=0.08, min_child_weight=100, subsample=0.8, colsample_bytree=0.7,
                     reg_lambda=5.0, n_jobs=2, random_state=SEED, tree_method="hist", multi_strategy="one_output_per_tree")
    return m.fit(x, y)


def quantile_pmf(m, x, K):
    """Turn predicted quantiles into a pmf: piecewise-linear CDF evaluated at k + 0.5."""
    q = np.sort(np.maximum(m.predict(x), -0.5), axis=1)
    out = np.zeros((len(q), K), np.float32)
    grid = np.arange(K - 1) + 0.5
    lv = np.concatenate([[0.0], QLV, [1.0]])
    for i, row in enumerate(q):
        xs = np.concatenate([[-0.5], row, [max(row[-1] * 1.4, row[-1] + 3)]])
        xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-6)
        c = np.interp(grid, xs, lv)
        out[i, :K - 1] = np.diff(np.concatenate([[0.0], c]))
        out[i, K - 1] = 1 - c[-1]
    out = np.clip(out, 1e-7, None)
    return out / out.sum(axis=1, keepdims=True)
