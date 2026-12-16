"""BB-E67 (E38) multivariate stats given minutes: independent / Gaussian / t / empirical copula, and the structural form
pts = pts3 + 3*fg3m (dependence between points and threes carried by construction). Evaluation: scaled energy score on
(pts,reb,ast,fg3m), PRA CRPS, PRA log score (kernel-smoothed sample pmf), pts-3PM correlation recovery. usage: copula4.py val|test"""
import json, sys, time
import numpy as np, pandas as pd
from scipy.stats import norm, t as student
from labs.basketball.phase2 import models as M
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase3.perf import evalu as V
from labs.basketball.phase4.player import common as C, perf_engine as E

S = 200
ST4 = ["pts", "reb", "ast", "fg3m"]
ST4S = ["pts3", "reb", "ast", "fg3m"]
KM = {"pts": 71, "reb": 31, "ast": 25, "fg3m": 16, "pts3": 61}


def margins(f, ev, s, stats):
    m = f["min"].to_numpy(float)
    out = {}
    for st in stats:
        r = np.load(C.OUT / f"rates_{st}_{s}.npz")
        out[st] = V.nb_pmf((r["rate"].astype(float) * m)[ev], r["phi"].astype(float)[ev], KM[st])
    return out


def rand_u(y, pmf, rng):
    y = np.minimum(y.astype(int), pmf.shape[1] - 1); cdf = np.cumsum(pmf, 1)
    hi = cdf[np.arange(len(y)), y]; lo = hi - pmf[np.arange(len(y)), y]
    return np.clip(lo + rng.random(len(y)) * (hi - lo), 1e-6, 1 - 1e-6)


def draw(pmfs, U, stats):
    """U: (n,S,d) uniforms -> integer samples (n,S,d) through each row's marginal."""
    n = U.shape[0]; out = np.zeros(U.shape, np.int16)
    for j, st in enumerate(stats):
        cdf = np.cumsum(pmfs[st], 1)
        for a in range(0, n, 2000):
            sl = slice(a, a + 2000)
            out[sl, :, j] = (U[sl, :, j][:, :, None] > cdf[sl][:, None, :-1]).sum(2)
    return out


def uniforms(kind, n, grp, tr_u, tr_grp, R, df, rng, cell_min=400):
    d = tr_u.shape[1]
    if kind == "indep":
        return rng.random((n, S, d))
    if kind in ("gauss", "gauss_grp"):
        L = np.linalg.cholesky(R["global"] + 1e-6 * np.eye(d))
        z = rng.standard_normal((n, S, d)) @ L.T
        if kind == "gauss_grp":
            for g, Rg in R["grp"].items():
                m = grp == g
                if m.any():
                    Lg = np.linalg.cholesky(Rg + 1e-6 * np.eye(d))
                    z[m] = rng.standard_normal((m.sum(), S, d)) @ Lg.T
        return norm.cdf(z)
    if kind.startswith("t"):
        L = np.linalg.cholesky(R["global"] + 1e-6 * np.eye(d))
        z = rng.standard_normal((n, S, d)) @ L.T
        w = np.sqrt(df / rng.chisquare(df, (n, S, 1)))
        return student.cdf(z * w, df)
    if kind == "emp":
        U = np.zeros((n, S, d))
        glob = np.arange(len(tr_u))
        for g in np.unique(grp):
            m = np.flatnonzero(grp == g)
            pool = np.flatnonzero(tr_grp == g)
            if len(pool) < cell_min:
                pool = glob
            pick = rng.integers(0, len(pool), (len(m), S))
            U[m] = tr_u[pool][pick]
        return np.clip(U + rng.normal(0, 0.01, U.shape), 1e-6, 1 - 1e-6)     # small smoothing jitter on the copula


def eval_rows(samp, y, scale, struct):
    """samp (n,S,4) in model coordinates; y (n,4) in model coordinates. Returns energy score (scaled, evaluated in
    (pts,reb,ast,fg3m) coordinates), PRA CRPS, PRA samples."""
    x = samp.astype(float)
    if struct:
        x = x.copy(); x[:, :, 0] = x[:, :, 0] + 3 * x[:, :, 3]; yy = y.copy(); yy[:, 0] = yy[:, 0] + 3 * yy[:, 3]
    else:
        yy = y
    xs, ys = x / scale, yy / scale
    h = S // 2
    t1 = np.linalg.norm(xs - ys[:, None, :], axis=2).mean(1)
    t2 = np.linalg.norm(xs[:, :h] - xs[:, h:2 * h], axis=2).mean(1)
    es = t1 - 0.5 * t2
    pra = x[:, :, 0] + x[:, :, 1] + x[:, :, 2]; ypra = yy[:, 0] + yy[:, 1] + yy[:, 2]
    crps = np.abs(pra - ypra[:, None]).mean(1) - 0.5 * np.abs(pra[:, :h] - pra[:, h:2 * h]).mean(1)
    # smoothed sample log score of PRA: Gaussian kernel (bandwidth 1.5 + 0.12*sd) on the integer lattice
    sd = pra.std(1) + 1e-3; bw = 1.5 + 0.12 * sd
    ll = np.log(np.mean(np.exp(-0.5 * ((ypra[:, None] - pra) / bw[:, None]) ** 2) / (bw[:, None] * np.sqrt(2 * np.pi)), 1) + 1e-12)
    return es, crps, -ll, x, yy


def run(stage):
    f = E.load(); f["pts3"] = f["pts"] - 3 * f["fg3m"]; keep = one_row_per_player(f)
    frozen = json.load(open(C.OUT / "frozen_copula.json")) if stage == "test" else {}
    seasons = C.VAL if stage == "val" else C.TEST
    pl = f.played.to_numpy() == 1
    tr_sd = {st: f[st][(f.season >= 2017) & (f.season < 2023) & pl].std() for st in ST4}
    scale = np.array([tr_sd[s] for s in ST4])
    variants = {"indep": ("indep", ST4, None), "gauss": ("gauss", ST4, None), "gauss_grp": ("gauss_grp", ST4, None),
                "t4": ("t", ST4, 4), "t8": ("t", ST4, 8), "t20": ("t", ST4, 20), "emp": ("emp", ST4, None),
                "s_indep": ("indep", ST4S, None), "s_gauss": ("gauss", ST4S, None), "s_t8": ("t", ST4S, 8), "s_emp": ("emp", ST4S, None)}
    if stage == "test":
        variants = {k: v for k, v in variants.items() if k in frozen["variants"]}
    for s in seasons:
        path = C.OUT / f"cop_{stage}_{s}.npz"
        if path.exists():
            continue
        t0 = time.time(); rng = np.random.default_rng(11 + s)
        ev = (f.season == s).to_numpy() & keep & pl
        trd = ((f.season >= s - 2) & (f.season < s)).to_numpy() & pl & keep
        grp = f.grp.to_numpy(int)
        res = {"idx": np.flatnonzero(ev)}
        pm_all = {st: margins(f, ev, s, [st])[st] for st in set(ST4 + ST4S)}
        pm_tr = {st: margins(f, trd, s, [st])[st] for st in set(ST4 + ST4S)}
        for name, (kind, stats, df) in variants.items():
            struct = stats is ST4S
            y_tr = np.column_stack([f[st].to_numpy(float)[trd] for st in stats])
            tr_u = np.column_stack([rand_u(y_tr[:, j], pm_tr[st], rng) for j, st in enumerate(stats)])
            Z = norm.ppf(tr_u)
            R = {"global": np.corrcoef(Z.T), "grp": {g: np.corrcoef(Z[grp[trd] == g].T) for g in np.unique(grp[trd]) if (grp[trd] == g).sum() > 400}}
            y_ev = np.column_stack([f[st].to_numpy(float)[ev] for st in stats])
            U = uniforms(kind, ev.sum(), grp[ev], tr_u, grp[trd], R, df, rng)
            samp = draw({st: pm_all[st] for st in stats}, U, stats)
            es, crps, logs, x, yy = eval_rows(samp, y_ev, scale, struct)
            res[f"{name}__es"], res[f"{name}__pra_crps"], res[f"{name}__pra_logs"] = es, crps, logs
            res[f"{name}__qpra"] = np.quantile((x[:, :, 0] + x[:, :, 1] + x[:, :, 2]), [.025, .05, .1, .25, .5, .75, .9, .95, .975], axis=1).T.astype(np.float32)
            one = x[:, 0, :]                                     # one draw per row: pooled correlation of (pts,fg3m)
            res[f"{name}__corr_pts_3pm"] = np.array([np.corrcoef(one[:, 0], one[:, 3])[0, 1]])
            res[f"{name}__corr_pra_var"] = np.array([((x[:, :, 0] + x[:, :, 1] + x[:, :, 2]).var(1)).mean()])
            res["y_pra"] = (yy[:, 0] + yy[:, 1] + yy[:, 2]); res["obs_corr_pts_3pm"] = np.array([np.corrcoef(yy[:, 0], yy[:, 3])[0, 1]])
            res["obs_pra_dev2"] = np.array([((yy[:, 0] + yy[:, 1] + yy[:, 2]) ** 2).mean()])
            print(stage, s, name, "ES", round(es.mean(), 4), "PRA crps", round(crps.mean(), 4), "logs", round(logs.mean(), 4),
                  "corr", round(float(res[f'{name}__corr_pts_3pm'][0]), 3), "obs", round(float(res['obs_corr_pts_3pm'][0]), 3), round(time.time() - t0), flush=True)
        np.savez(path, **res)


if __name__ == "__main__":
    run(sys.argv[1])
