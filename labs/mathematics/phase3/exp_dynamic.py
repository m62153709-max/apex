"""MATH-E26..E30: dynamic vs static strength with one estimation framework across sports.

uv run python -m labs.mathematics.phase3.exp_dynamic nba|nfl|mlb|atp|wta
Likelihood: Gaussian margin y_g ~ N(h_a - h_b + hfa*home, r + P_a + P_b)  (logistic win for tennis).
Latent: random-walk ratings, drift q per game, offseason regression rho / jump tau, prior variance p0.
Estimation: type-II maximum likelihood (Nelder-Mead on the exact one-step predictive likelihood), train window for the
validation check, train+validation for the frozen test run. Cost: O(G) per pass; NBA 0.2 s, ATP 0.9 s per pass.
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from apex import metrics as M
from labs.mathematics.phase3 import common3 as C, data as D
from labs.mathematics.phase3.lib import statespace as ss

EID = {"nba": "MATH-E26", "nfl": "MATH-E27", "mlb": "MATH-E28", "atp": "MATH-E29", "wta": "MATH-E30"}
MIN = {"nba": 0.02, "nfl": 0.03, "mlb": 0.007, "atp": 0.001, "wta": 0.001}
TITLE = {"nba": "NBA team margin", "nfl": "NFL team margin", "mlb": "MLB run margin", "atp": "ATP match winner",
         "wta": "WTA match winner"}
MAXIT = {"nba": 500, "nfl": 500, "mlb": 400, "atp": 220, "wta": 220}
HYP = {"nba": "MATH-H11", "nfl": "MATH-H11", "mlb": "MATH-H11", "atp": "MATH-H11", "wta": "MATH-H11"}


def fit_all(d, n, kind, est, sport, log):
    arr = (d.a.to_numpy(), d.b.to_numpy(), d.y.to_numpy(), d.home.to_numpy(), d.season.to_numpy(), n)
    out = {}
    mi = MAXIT[sport]
    start = dict(q=0.02, rho=0.8, tau=0.05) if kind == "gaussian" else dict(q=0.002, rho=0.95, tau=0.01, p0=0.4, hfa=0.0)
    free = ("q", "r", "hfa", "rho", "tau", "p0") if kind == "gaussian" else ("q", "rho", "tau", "p0")
    if kind == "gaussian":
        start["p0"] = float(np.var(d.y[est])) * 0.1
        start["q"] = float(np.var(d.y[est])) * 0.0005
        start["r"] = float(np.var(d.y[est]))
        start["tau"] = float(np.var(d.y[est])) * 0.02
    t = time.time()
    free2 = tuple(f for f in free if f != "q")
    st2 = {**start, "q": 0.0}
    out["kf_seasonal"] = ss.fit_filter(*arr[:5], n, kind=kind, est_mask=est, free=free2, start=st2, maxiter=mi)[:2]
    log(f"  kf_seasonal nll={out['kf_seasonal'][1]:.1f} {out['kf_seasonal'][0].as_dict()} ({time.time()-t:.0f}s)")
    # dynamic filter nests the seasonal one (q=0): two starts, default and seasonal optimum with small q; keep the best
    t = time.time()
    sp = out["kf_seasonal"][0].as_dict()
    st_b = {**sp, "q": max(start["q"], 1e-3)}
    cand = [ss.fit_filter(*arr[:5], n, kind=kind, est_mask=est, free=free, start=start, maxiter=mi)[:2],
            ss.fit_filter(*arr[:5], n, kind=kind, est_mask=est, free=free, start=st_b, maxiter=mi)[:2]]
    out["kf_dyn"] = min(cand, key=lambda c: c[1])
    log(f"  kf_dyn nll={out['kf_dyn'][1]:.1f} (starts {[round(c[1],1) for c in cand]}) {out['kf_dyn'][0].as_dict()} ({time.time()-t:.0f}s)")
    t = time.time()
    out["elo"] = ss.fit_elo(*arr[:5], n, kind=kind, est_mask=est, objective="nll", maxiter=250)
    log(f"  elo nll={out['elo'][1]:.1f} {out['elo'][0]} ({time.time()-t:.0f}s)")
    if kind == "gaussian":
        out["elo_crps"] = ss.fit_elo(*arr[:5], n, kind=kind, est_mask=est, objective="crps", maxiter=250)
        log(f"  elo_crps {out['elo_crps'][0]}")
    return out


def predict(d, n, kind, fits):
    a, b, y, h, s = d.a.to_numpy(), d.b.to_numpy(), d.y.to_numpy(), d.home.to_numpy(), d.season.to_numpy()
    P = {}
    for k in ("kf_dyn", "kf_seasonal"):
        prm = fits[k][0]
        if kind == "gaussian":
            m, v = ss.run_gaussian(a, b, y, h, s, n, prm)
            P[k] = (m, np.sqrt(v))
        else:
            p, _, _ = ss.run_logistic(a, b, y, h, s, n, prm)
            P[k] = p
    for k in ("elo", "elo_crps"):
        if k not in fits:
            continue
        e = fits[k][0]
        m = ss.run_elo(a, b, y, h, s, n, e["K"], e["rho"], e["hfa"], e["c"], kind=kind)
        P[k] = (m, np.full(len(m), e["s"])) if kind == "gaussian" else m
    return P


def main(sport):
    log = lambda s: print(s, flush=True)
    d, names = D.load(sport)
    kind, n, mn = D.KIND[sport], len(names), MIN[sport]
    log(f"{sport}: {len(d)} games, {n} entities, kind={kind}")
    est_A = (d.split == "train").to_numpy()
    est_B = d.split.isin(["train", "val"]).to_numpy()
    log("fit A (train)")
    fa = fit_all(d, n, kind, est_A, sport, log)
    pa = predict(d, n, kind, fa)
    C.jdump({"A": {k: (v[0].as_dict() if hasattr(v[0], "as_dict") else v[0]) | {"nll": v[1]} for k, v in fa.items()}},
            C.RES / f"{EID[sport]}_fitA.json")
    log("fit B (train+val)")
    fb = fit_all(d, n, kind, est_B, sport, log)
    pb = predict(d, n, kind, fb)
    C.jdump({"A": {k: (v[0].as_dict() if hasattr(v[0], "as_dict") else v[0]) | {"nll": v[1]} for k, v in fa.items()},
             "B": {k: (v[0].as_dict() if hasattr(v[0], "as_dict") else v[0]) | {"nll": v[1]} for k, v in fb.items()}},
            C.RES / f"{EID[sport]}_fits.json")
    models = list(pa.keys())
    # assemble predictions: val rows from fit A, test rows from fit B
    vm, tm = (d.split == "val").to_numpy(), (d.split == "test").to_numpy()
    keep = vm | tm
    rows = d[keep].reset_index(drop=True)
    out = pd.DataFrame({"event_id": rows.event_id, "event_time": rows.t, "season": rows.season,
                        "split": np.where(rows.split == "val", "val", "test"), "y": rows.y})
    for k in models:
        if kind == "gaussian":
            mu = np.where(vm, pa[k][0], pb[k][0])[keep]
            sg = np.where(vm, pa[k][1], pb[k][1])[keep]
            out[f"mu__{k}"], out[f"sigma__{k}"] = mu, sg
        else:
            out[f"p__{k}"] = np.clip(np.where(vm, pa[k], pb[k])[keep], 1e-6, 1 - 1e-6)
    out.to_parquet(C.RES / f"{EID[sport]}_preds.parquet")
    # scores
    def loss(df, k):
        y = df.y.to_numpy(float)
        if kind == "gaussian":
            return M.crps_gaussian_each(y, df[f"mu__{k}"].to_numpy(float), df[f"sigma__{k}"].to_numpy(float))
        return M.log_loss_each(y, df[f"p__{k}"].to_numpy(float))

    summary = {"sport": sport, "kind": kind, "n_games": len(d)}
    for sp in ("val", "test"):
        t = out[out.split == sp]
        summary[sp] = {k: float(loss(t, k).mean()) for k in models}
        if kind == "gaussian":      # win log loss from the margin forecast (ties dropped)
            nt = t[t.y != 0]
            summary[sp + "_winLL"] = {k: float(M.log_loss(
                (nt.y > 0).to_numpy(float), norm.cdf(nt[f"mu__{k}"] / nt[f"sigma__{k}"]).clip(1e-6, 1 - 1e-6)))
                for k in models}
    tt = out[out.split == "test"]
    days = C.day_of(tt.event_time)
    cmp = {}
    for b in [m for m in models if m != "kf_dyn"]:
        cmp[b] = C.compare(loss(tt, "kf_dyn"), loss(tt, b), days, mn)
    vv = out[out.split == "val"]
    cmp_val = {b: C.compare(loss(vv, "kf_dyn"), loss(vv, b), C.day_of(vv.event_time), mn) for b in models if b != "kf_dyn"}
    summary["test_vs"], summary["val_vs"] = cmp, cmp_val
    if sport == "nba":
        try:
            e19 = pd.read_parquet(C.HERE.parents[2] / "artifacts" / "predictions" / "MATH-E19.parquet")
            e19 = e19[e19.split == "test"].merge(tt[["event_id", "mu__kf_dyn", "sigma__kf_dyn", "y"]], on="event_id",
                                                 suffixes=("", "_m"))
            y = e19.y.to_numpy(float)
            ours = M.crps_gaussian_each(y, e19["mu__kf_dyn"].to_numpy(), e19["sigma__kf_dyn"].to_numpy())
            summary["vs_MATH_E19_test"] = {"n": len(e19), "mean_ours": float(ours.mean())}
            for k in ("kalman", "elo_linear"):
                ref = M.crps_gaussian_each(y, e19[f"mu__{k}"].to_numpy(float), e19[f"sigma__{k}"].to_numpy(float))
                summary["vs_MATH_E19_test"][k] = float(ref.mean())
                summary["vs_MATH_E19_test"][f"diff_vs_{k}"] = M.paired_bootstrap(ours - ref, C.day_of(e19.event_time))
        except Exception as ex:      # keep going; recorded
            summary["vs_MATH_E19_test"] = {"error": str(ex)}
    summary["fitsB"] = {k: (v[0].as_dict() if hasattr(v[0], "as_dict") else v[0]) | {"nll": v[1]} for k, v in fb.items()}
    summary["fitsA"] = {k: (v[0].as_dict() if hasattr(v[0], "as_dict") else v[0]) | {"nll": v[1]} for k, v in fa.items()}
    C.jdump(summary, C.RES / f"{EID[sport]}_summary.json")
    # primary = kf_dyn vs elo
    prim = cmp["elo"]
    desc = {
        "kf_dyn": {"description": "random-walk rating Kalman filter, all 6 hyperparameters by type-II ML",
                   "params": summary["fitsB"]["kf_dyn"], "complexity": "medium"},
        "kf_seasonal": {"description": "same filter with q=0 (static within season, pooled across seasons)",
                        "params": summary["fitsB"]["kf_seasonal"], "complexity": "low"},
        "elo": {"description": "Elo with K, season carry, hfa, new-entrant boost c; log-likelihood tuned on the same window",
                "params": summary["fitsB"]["elo"], "complexity": "low"}}
    if "elo_crps" in models:
        desc["elo_crps"] = {"description": "Elo tuned directly on CRPS", "params": summary["fitsB"]["elo_crps"],
                            "complexity": "low"}
    split_desc = dict(zip(("train", "val", "test"), (D.SPLITS[sport]["val"], D.SPLITS[sport]["val"], D.SPLITS[sport]["test"])))
    sp = D.SPLITS[sport]
    meta = {
        "id": EID[sport], "sport": {"nba": "nba", "nfl": "nfl", "mlb": "mlb", "atp": "tennis", "wta": "tennis"}[sport],
        "title": f"Dynamic vs static strength, one framework: {TITLE[sport]}", "hypothesis_ids": ["MATH-H11"],
        "task": "continuous" if kind == "gaussian" else "binary",
        "dataset": {"sources": ["see labs.mathematics.phase3.data"], "n_train": int((d.split == 'train').sum()),
                    "n_val": int(vm.sum()), "n_test": int(tm.sum()),
                    "train_period": f"{sp['warm_end']+1}-{sp['val'][0]-1} (warm-up before)",
                    "val_period": f"{sp['val'][0]}-{sp['val'][1]}", "test_period": f"{sp['test'][0]}-{sp['test'][1]} (previously examined seasons)"},
        "models": desc, "baseline": "elo", "primary": "kf_dyn", "status": prim["status"],
        "n_variants_tried": len(models) * 2, "selection_data": "train seasons only for fit A; train+val for frozen fit B",
        "min_effect": mn,
        "interpretation": (f"Test {'CRPS' if kind=='gaussian' else 'log loss'} kf_dyn minus elo {prim['mean']:+.4f} "
                           f"[{prim['ci95'][0]:+.4f}, {prim['ci95'][1]:+.4f}], minimum {mn}. Test means: " +
                           ", ".join(f"{k} {v:.4f}" for k, v in summary['test'].items())),
        "weaknesses": ("Diagonal assumed-density filter ignores cross-covariance of ratings (full-covariance ablation "
                       "in NBA summary); one global drift variance for all teams/players; no lineup/roster/injury "
                       "information; tennis ratings are surface-blind; ties in NFL scored as margin 0; all test seasons previously examined."),
        "next_action": "Frozen-spec proposal only if the auditor replicates; see report for cross-sport drift table.",
        "run_command": f"uv run python -m labs.mathematics.phase3.exp_dynamic {sport}",
    }
    C.save_experiment(meta, out)
    log(f"{EID[sport]} {prim['status']} {prim['mean']:+.4f} {prim['ci95']}")
    log(str({k: round(v, 4) for k, v in summary['test'].items()}))


if __name__ == "__main__":
    main(sys.argv[1])
