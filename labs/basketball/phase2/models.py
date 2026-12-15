"""Player models: participation, minutes, per-minute rates, and predictive distributions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from xgboost import XGBClassifier, XGBRegressor

from apex import SEED
from labs.basketball.phase2 import features as F
from labs.basketball.phase2.data import OUT, STATS
from labs.basketball.ratings import efficiency
from labs.basketball.common import tuned as phase1_tuned

PARAMS = OUT / "player_params.json"
KMAX = {"pts": 71, "reb": 31, "ast": 25, "fg3a": 26, "fg3m": 16, "pra": 116}
KGRID = [0.1, 5, 10, 25, 50, 100, 200, 400]
NODES = 31
STATUS_ONEHOT = [f"st{i}" for i in range(1, 6)]
PPLAY = (["submitted", "share3", "share10", "miss", "days_since", "em0", "em2", "em4", "last_min", "st_ew", "last_st",
          "n", "season_n", "team_gp", "rest", "new_team", "playoff", "min_sd"] + STATUS_ONEHOT)
CONTEXT = ["exp_pts", "exp_margin", "exp_pace"]
TEAM = ["vac", "newvac", "vac_use", "newvac_use", "pos_newvac", "team_qmin", "rank", "opp_vac", "opp_newvac"]
MINF = (["em0", "em1", "em2", "em3", "em4", "last_min", "min_sd", "st_ew", "last_st", "n", "season_n", "miss",
         "share3", "share10", "days_since", "team_gp", "rest", "new_team", "playoff", "pos", "home", "submitted"]
        + STATUS_ONEHOT + CONTEXT + TEAM)


def prepare(f: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Add status dummies, team-strength context and teammate-availability features."""
    g = g.sort_values(["tip", "game_id"]).reset_index(drop=True)
    e = efficiency(g, **phase1_tuned()["nba"]["eff"])
    ctx = []
    for side, sign, idc in (("h", 1, "home_id"), ("a", -1, "away_id")):
        ctx.append(pd.DataFrame({"game_id": g.game_id, "team_id": g[idc].astype("int64"),
                                 "exp_pts": (e.eff_total + sign * e.eff_margin) / 2, "exp_margin": sign * e.eff_margin,
                                 "exp_pace": e.eff_pace}))
    f = f.merge(pd.concat(ctx), on=["game_id", "team_id"], how="left")
    for i in range(1, 6):
        f[f"st{i}"] = (f.status == i).astype(np.int8)
    # deterministic availability prior (status table, else recent participation); used only for teammate features
    q = 0.30 + 0.65 * f.share3.to_numpy()
    s = f.status.to_numpy()
    for code, val in ((1, 0.001), (2, 0.02), (3, 0.53), (4, 0.92), (5, 0.85)):
        q = np.where(s == code, val if code < 5 else np.minimum(val, q + 0.3), q)
    q = np.where((s == 0) & (f.submitted == 1), np.minimum(q + 0.03, 0.98), q)
    e_ = f.em1.to_numpy(float)
    use = (f.S3_use / (f.S3_min + 1e-9)).clip(0, 1.2).to_numpy(float)
    rec = f.share3.to_numpy(float)
    d = pd.DataFrame({"game_id": f.game_id, "team_id": f.team_id, "pos": f.pos,
                      "vac": e_ * (1 - q), "newvac": e_ * (rec - q), "vac_use": e_ * use * (1 - q),
                      "newvac_use": e_ * use * (rec - q), "qmin": e_ * q})
    own = d[["vac", "newvac", "vac_use", "newvac_use"]]
    team = d.groupby(["game_id", "team_id"])[["vac", "newvac", "vac_use", "newvac_use", "qmin"]].transform("sum")
    for c in ["vac", "newvac", "vac_use", "newvac_use"]:
        f[c] = (team[c] - own[c]).astype(np.float32)
    f["team_qmin"] = team.qmin.astype(np.float32)
    f["pos_newvac"] = (d.groupby(["game_id", "team_id", "pos"]).newvac.transform("sum") - d.newvac).astype(np.float32)
    f["rank"] = d.groupby(["game_id", "team_id"]).qmin.rank(ascending=False).astype(np.float32)
    tv = d.groupby(["game_id", "team_id"])[["vac", "newvac"]].sum().reset_index()
    tv = tv.rename(columns={"team_id": "opp_id", "vac": "opp_vac", "newvac": "opp_newvac"})
    f = f.merge(tv, on=["game_id", "opp_id"], how="left")
    f["q_prior"] = q.astype(np.float32)
    return f


# ---------------------------------------------------------------- tuned simple model (baseline)
def position_prior(tr):
    d = len(F.DECAYS) - 1
    pr = {}
    for s in STATS:
        pr[s] = [float(tr[s][tr.pos == k].sum() / max(tr["min"][tr.pos == k].sum(), 1)) for k in (0, 1, 2)]
    return pr


def rate(f, stat, d, k, prior):
    pr = np.asarray(prior[stat])[f.pos.to_numpy(int)]
    return (f[f"S{d}_{stat}"].to_numpy(float) + k * pr) / (f[f"S{d}_min"].to_numpy(float) + k)


def tune_baseline(tr, val):
    """Choose minutes weight, and (decay, shrinkage) per stat, by validation absolute error."""
    prior = position_prior(tr)
    v = val[val.played == 1]
    mins = {a: float(np.mean(np.abs(v["min"] - v[f"em{a}"]))) for a in range(len(F.ALPHAS))}
    out = {"alpha": min(mins, key=mins.get), "prior": prior, "rate": {}, "alpha_mae": mins}
    for s in STATS:
        res = {(d, k): float(np.mean((v[s] - rate(v, s, d, k, prior) * v["min"]) ** 2))
               for d in range(len(F.DECAYS)) for k in KGRID}
        out["rate"][s] = list(min(res, key=res.get))
    return out


LINMIN = ["em0", "em1", "em2", "em3", "em4", "last_min", "st_ew", "last_st", "miss", "share10"]


def fit_linear_minutes(pl):
    x = np.column_stack([np.ones(len(pl)), pl[LINMIN].to_numpy(float)])
    return np.linalg.lstsq(x, pl["min"].to_numpy(float), rcond=None)[0]


def linear_minutes(coef, f):
    return np.clip(coef[0] + f[LINMIN].to_numpy(float) @ coef[1:], 1.0, 44.0)


# ---------------------------------------------------------------- learners
def fit_pplay(tr):
    m = XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.04, min_child_weight=50, subsample=0.8,
                      colsample_bytree=0.8, reg_lambda=5.0, n_jobs=2, random_state=SEED, tree_method="hist",
                      eval_metric="logloss")
    return m.fit(tr[PPLAY].to_numpy(np.float32), tr.played.to_numpy(int))


def p_play(m, f):
    p = m.predict_proba(f[PPLAY].to_numpy(np.float32))[:, 1]
    return np.where(f.status.to_numpy() == 1, np.minimum(p, 0.01), p)


def reg(n=500, depth=4, **kw):
    base = dict(n_estimators=n, max_depth=depth, learning_rate=0.03, min_child_weight=60, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=5.0, n_jobs=2, random_state=SEED, tree_method="hist")
    base.update(kw)
    return XGBRegressor(**base)


# ---------------------------------------------------------------- distributions
def fit_minutes_spread(mhat, y, bins=12):
    """Empirical residual quantiles of minutes (played rows) within bins of the projection."""
    edges = np.quantile(mhat, np.linspace(0, 1, bins + 1))[1:-1]
    b = np.digitize(mhat, edges)
    lv = (np.arange(NODES) + 0.5) / NODES
    q = np.stack([np.quantile((y - mhat)[b == i], lv) for i in range(bins)])
    return {"edges": edges.tolist(), "q": q.tolist()}


def minute_nodes(spread, mhat):
    q = np.asarray(spread["q"])[np.digitize(mhat, spread["edges"])]
    return np.clip(mhat[:, None] + q, 0.5, 58.0)


def nb_logpmf(k, mu, r):
    return gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu))


def fit_size(y, mu):
    """NegBin size by maximum likelihood over a log grid."""
    grid = np.exp(np.linspace(np.log(1.0), np.log(300.0), 60))
    mu = np.clip(mu, 1e-3, None)
    ll = [nb_logpmf(y, mu, r).sum() for r in grid]
    return float(grid[int(np.argmax(ll))])


def pmf(rate_, nodes, size, K, chunk=4000):
    """Predictive pmf over 0..K-1 (top bin = tail), conditional on playing: NB mixed over minute nodes."""
    n = len(rate_)
    out = np.zeros((n, K), np.float32)
    k = np.arange(K - 1, dtype=np.float64)
    c = gammaln(k + size) - gammaln(size) - gammaln(k + 1)
    for i in range(0, n, chunk):
        mu = np.clip(rate_[i:i + chunk, None] * nodes[i:i + chunk], 1e-4, None)
        a = size * np.log(size / (size + mu))
        b = np.log(mu / (size + mu))
        lp = c[None, None, :] + a[:, :, None] + b[:, :, None] * k[None, None, :]
        out[i:i + chunk, :K - 1] = np.exp(lp).mean(axis=1)
    out[:, K - 1] = np.clip(1 - out[:, :K - 1].sum(axis=1), 0, None)
    return out / out.sum(axis=1, keepdims=True)


def unconditional(p_cond, pp):
    out = p_cond * pp[:, None]
    out[:, 0] += 1 - pp
    return out / out.sum(axis=1, keepdims=True)


def pmf_quantiles(p, levels):
    c = np.cumsum(p, axis=1)
    return np.stack([(c < lv - 1e-9).sum(axis=1) for lv in levels], axis=1)
