"""BB-E66 (MATH-E37 NBA) additive quantile regression / GAM / boosted quantiles vs the strong simple baseline and Phase II.
Given actual minutes (played rows). Targets pts, reb, ast, fg3m. usage: gamqr.py val|test"""
import json, sys, time
import numpy as np, pandas as pd
import statsmodels.api as sm
from apex.metrics import quantile_crps_each
from labs.basketball.phase2 import models as M
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase3.perf import core as PC, evalu as V
from labs.basketball.phase4.player import common as C, perf_engine as E
from labs.mathematics.phase3.lib import quantile as Q, gam as G

L9 = [.025, .05, .1, .25, .5, .75, .9, .95, .975]
STATS = ["pts", "reb", "ast", "fg3m"]
CFG = {"lam": [30.0, 300.0], "alpha": [3.0, 300.0]}


def pmf_quantiles(pm, levels):
    cdf = np.cumsum(pm, 1)
    out = np.zeros((len(pm), len(levels)))
    for j, t in enumerate(levels):
        k = (cdf < t).sum(1).clip(0, pm.shape[1] - 1)
        lo = np.where(k > 0, cdf[np.arange(len(pm)), np.maximum(k - 1, 0)], 0.0)
        hi = cdf[np.arange(len(pm)), k]
        w = np.where(hi > lo, (t - lo) / np.maximum(hi - lo, 1e-12), 0.5)
        out[:, j] = k - 0.5 + w          # continuity-corrected: mass k spread over [k-.5, k+.5]
    return np.maximum(out, 0)


def feats(f, stat, mu0):
    st = stat
    return np.column_stack([np.sqrt(np.clip(mu0, 1e-3, None)), f["min"].to_numpy(float), np.minimum(f.rest.to_numpy(float), 5),
                            np.log1p(f.n.to_numpy(float)), np.log(np.clip(f[f"allow_{st}"].to_numpy(float), 0.3, 3)),
                            np.log(f.opp_pace.to_numpy(float) / 98.0), f.home.to_numpy(float),
                            np.log(np.clip(f.usage_r.to_numpy(float), 0.5, 3))])      # smooth: 0..4


def p2_nb(stat, s, f, idx):
    ref = np.load(C.PROCESSED / "basketball_p3" / "perf" / f"p2ref_{s}.npz")
    key = pd.DataFrame({"game_id": ref["game_id"], "athlete_id": ref["athlete_id"], "j": np.arange(len(ref["game_id"]))})
    kk = pd.DataFrame({"game_id": f.game_id.to_numpy()[idx], "athlete_id": f.athlete_id.to_numpy()[idx]}).merge(key.drop_duplicates(["game_id", "athlete_id"]), on=["game_id", "athlete_id"], how="left")
    j = kk.j.to_numpy()
    ok = ~np.isnan(j); j = np.where(ok, j, 0).astype(int)
    rate = ref[f"boost_rate_{stat}"][j]; size = float(ref[f"boost_size_{stat}"])
    return rate, np.full(len(idx), 1 / size), ok


def run(stage):
    f = E.load(); keep = one_row_per_player(f)
    cfgf = C.OUT / "frozen_gamqr.json"
    frozen = json.load(open(cfgf)) if stage == "test" else {}
    seasons = C.VAL if stage == "val" else C.TEST
    for stat in STATS:
        for s in seasons:
            path = C.OUT / f"gamqr_{stage}_{stat}_{s}.npz"
            if path.exists():
                continue
            t0 = time.time()
            r = np.load(C.OUT / f"rates_{stat}_{s}.npz"); rate, phi = r["rate"].astype(float), r["phi"].astype(float)
            m = f["min"].to_numpy(float); y = f[stat].to_numpy(float); pl = f.played.to_numpy() == 1
            tr = ((f.season >= 2017) & (f.season < s)).to_numpy() & pl; ev = (f.season == s).to_numpy() & keep & pl
            mu0 = rate * m
            X = feats(f, stat, mu0)
            idx = np.flatnonzero(ev)
            res = {"idx": idx, "y": y[idx]}
            # baseline
            pm = V.nb_pmf(mu0[ev], phi[ev], M.KMAX[stat]); sc = V.score(y[ev], pm)
            res["base_crps"], res["base_logs"] = sc["crps"], sc["logs"]
            res["q_base"] = pmf_quantiles(pm, L9); res["base_q"] = quantile_crps_each(y[ev], res["q_base"], L9)
            # Phase II boosted rates (exact pmf + quantile CRPS)
            pr, pphi, ok = p2_nb(stat, s, f, idx)
            pm2 = V.nb_pmf(pr * m[ev], pphi, M.KMAX[stat]); sc2 = V.score(y[ev], pm2)
            res["q_p2"] = pmf_quantiles(pm2, L9); res["p2_crps"], res["p2_q"] = np.where(ok, sc2["crps"], np.nan), np.where(ok, quantile_crps_each(y[ev], res["q_p2"], L9), np.nan)
            # additive QR on sqrt scale; lam chosen on val and frozen
            sub = np.flatnonzero(tr)[::2]                   # every other training row (dependence thinning + speed)
            for lam in (CFG["lam"] if stage == "val" else [frozen[stat]["lam"]]):
                aq = Q.AdditiveQuantile(L9, smooth=[0, 1, 2, 3, 4], n_knots=6, lam=lam).fit(X[sub], np.sqrt(y[sub]))
                q = aq.predict(X[ev]) ** 2
                res[f"q_aqr_{lam}"] = q; res[f"aqr_{lam}"] = quantile_crps_each(y[ev], q, L9)
                res[f"aqr_{lam}_cov80"] = np.array([((y[ev] >= q[:, 2]) & (y[ev] <= q[:, 6])).mean()])
            # linear QR (no smooths) as an interpretability reference
            lq = Q.AdditiveQuantile(L9, smooth=[], lam=1.0).fit(X[sub], np.sqrt(y[sub]))
            res["lqr"] = quantile_crps_each(y[ev], lq.predict(X[ev]) ** 2, L9)
            # boosted quantile regression (multi-quantile)
            xq = Q.xgb_quantiles(X[sub], np.sqrt(y[sub]), L9, X[ev]) ** 2
            res["q_xgbq"] = xq; res["xgbq"] = quantile_crps_each(y[ev], xq, L9)
            # NB-GAM: log mu = log mu0 + sum f_j(x_j) (Poisson IRLS, dispersion by group moments); shapes saved
            Xs = X[:, [1, 2, 3, 4, 5]]
            tg = np.flatnonzero(tr)[-120000:]
            lo_, hi_ = Xs[tg].min(0), Xs[tg].max(0)
            Xs = np.clip(Xs, lo_, hi_)
            for a in (CFG["alpha"] if stage == "val" else [frozen[stat]["alpha"]]):
                rg, bs = G.fit_gam(np.zeros((len(tg), 0)) if False else X[tg][:, [6]], Xs[tg], y[tg], sm.families.Poisson(), alpha=a, df=6, offset=np.log(np.clip(mu0[tg], 1e-3, None)))
                mu_g = np.asarray(G.predict_gam(rg, bs, X[ev][:, [6]], Xs[ev], offset=np.log(np.clip(mu0[ev], 1e-3, None))))
                mu_tr = np.asarray(G.predict_gam(rg, bs, X[tg][:, [6]], Xs[tg], offset=np.log(np.clip(mu0[tg], 1e-3, None))))
                phg = PC.moment_phi(y[tg], mu_tr, f.grp.to_numpy(int)[tg], np.ones(len(tg), bool))[f.grp.to_numpy(int)[ev]]
                pmg = V.nb_pmf(mu_g, phg, M.KMAX[stat]); scg = V.score(y[ev], pmg)
                res[f"q_gam_{a}"] = pmf_quantiles(pmg, L9); res[f"gam_{a}_crps"] = scg["crps"]; res[f"gam_{a}_q"] = quantile_crps_each(y[ev], res[f"q_gam_{a}"], L9)
                # partial effects on a grid (log-mean multiplier) for interpretability
                gridv = {}
                for j, nm in enumerate(["minutes", "rest", "log_exp", "log_allow", "log_pace"]):
                    lo, hi = np.percentile(Xs[tg][:, j], [5, 95]); g = np.linspace(lo, hi, 7)
                    base = np.tile(np.median(Xs[tg], 0), (7, 1)); alt = base.copy(); alt[:, j] = g
                    eff = np.log(np.asarray(G.predict_gam(rg, bs, np.full((7, 1), np.median(X[tg][:, 6])), alt, offset=np.zeros(7)))) - np.log(np.asarray(G.predict_gam(rg, bs, np.full((7, 1), np.median(X[tg][:, 6])), base, offset=np.zeros(7))))
                    gridv[nm] = (g.tolist(), eff.tolist())
                res[f"gam_{a}_shapes"] = np.array([json.dumps(gridv)])
            np.savez(path, **res)
            print(stage, stat, s, "base_q", round(res["base_q"].mean(), 4), "p2_q", round(np.nanmean(res["p2_q"]), 4),
                  {k: round(float(v.mean()), 4) for k, v in res.items() if k.startswith(("aqr_", "xgbq", "lqr")) and not k.endswith("cov80")},
                  {k: round(float(v.mean()), 4) for k, v in res.items() if k.startswith("gam_") and k.endswith("_q")}, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
