"""MATH-E34..E36: additive penalised quantile regression vs the Phase II boosted/MC models on NFL player yards.

uv run python -m labs.mathematics.phase3.exp_qr_nfl rec_yds|rush_yds|pass_yds
Model: conditional quantile  Q_tau(y|x) = g_tau(x) with g linear + P-spline terms (cubic, 2nd-difference penalty lambda);
optionally on sqrt(y) (quantile equivariance gives Q_tau(y) = (Q_tau(sqrt y))^2). Estimation: penalised check loss by
MM/IRLS, monotone via rearrangement. Same rows, features, walk-forward as labs.football.phase2.players.
Selection: lambda / smooth set / transform on validation 2018-2021 seasons only (walk-forward within validation).
"""
import itertools
import sys
import time

import numpy as np
import pandas as pd

from apex import PROCESSED, experiment, metrics as M
from labs.football.phase2 import common as FC, players as P
from labs.football.phase2.table import build_table
from labs.mathematics.phase3 import common3 as C
from labs.mathematics.phase3.lib import quantile as Q

EID = {"rec_yds": "MATH-E34", "rush_yds": "MATH-E35", "pass_yds": "MATH-E36"}
SRC = {"rec_yds": "NFL-E14", "rush_yds": "NFL-E13", "pass_yds": "NFL-E12"}
OUT = PROCESSED / "math_p3"
OUT.mkdir(exist_ok=True)
TAUS = np.array(FC.QS)
GRID = list(itertools.product((30.0, 300.0), ("none", "key"), ("raw", "sqrt")))


def table():
    f = OUT / "nfl_table.parquet"
    if f.exists():
        return pd.read_parquet(f)
    t = build_table()
    t = t[t.season >= 2013].reset_index(drop=True)
    t.to_parquet(f)
    return t


def smooth_idx(cols, kind, stat):
    if kind == "none":
        return []
    key = ["mu_base", "vol_hat", "rate_hat"]
    if kind == "key+share":
        key += [c for c in cols if c.startswith(("snap_pct_", "last_")) or c.startswith(f"{stat}_")][:6]
    return [cols.index(c) for c in dict.fromkeys(key) if c in cols]


def design(df, stat, cfg, priors, cols, med=None):
    a = P.augment(df, stat, cfg, priors)
    X = a[cols].to_numpy(float)
    if med is None:
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(X)
    X = np.where(bad, med, X)
    return X, med, a


def fit_predict(tr, te, stat, cfg, priors, cols, lam, smooth, trans):
    Xtr, med, atr = design(tr, stat, cfg, priors, cols)
    Xte, _, _ = design(te, stat, cfg, priors, cols, med)
    y = tr[f"y_{stat}"].to_numpy(float)
    yy = np.sqrt(np.maximum(y, 0)) if trans == "sqrt" else y
    m = Q.AdditiveQuantile(TAUS, smooth=smooth_idx(cols, smooth, stat), n_knots=6, lam=lam).fit(Xtr, yy)
    q = m.predict(Xte)
    if trans == "sqrt":
        q = np.maximum(q, 0) ** 2
    return np.maximum(q, 0.0)


def main(stat):
    log = lambda s: print(s, flush=True)
    t = table()
    spec = P.SPEC[stat]
    cfgs = __import__("json").loads((P.HERE / "players_config.json").read_text())["stats"][stat]
    cfg = cfgs["baseline"]
    priors = P.rate_prior(t, stat)
    pop = P.population(t, spec[6])
    cond = pop & (t.played == 1)
    cols = P.features(stat)
    srcmeta, src = experiment.load(SRC[stat])
    src = src.set_index("event_id")
    # ---- selection on validation (walk-forward inside validation)
    sel = {}
    t0 = time.time()
    for lam, smo, tr_ in GRID:
        losses = []
        for s in FC.VAL:
            a, b = t[cond & (t.season < s)], t[cond & (t.season == s)]
            q = fit_predict(a, b, stat, cfg, priors, cols, lam, smo, tr_)
            losses.append(M.quantile_crps_each(b[f"y_{stat}"].to_numpy(float), q, TAUS))
        sel[(lam, smo, tr_)] = float(np.concatenate(losses).mean())
        log(f"  val {lam} {smo} {tr_} {sel[(lam, smo, tr_)]:.4f} ({time.time()-t0:.0f}s)")
    best = min(sel, key=sel.get)
    edge = best[0] in (GRID[0][0], GRID[-1][0])
    log(f"best {best} edge_lambda={edge}")
    C.jdump({"grid": {str(k): v for k, v in sel.items()}, "best": best}, C.RES / f"{EID[stat]}_selection.json")
    # ---- frozen: walk-forward on val and test seasons with best config (and the unpenalised linear QR as ablation)
    rows = []
    variants = {"aqr": best, "lqr": (10.0, "none", best[2])}
    for s in FC.VAL + FC.TEST:
        a, b = t[cond & (t.season < s)], t[cond & (t.season == s)]
        if len(b) == 0:
            continue
        d = pd.DataFrame({"event_id": b.event_id.to_numpy(), "event_time": b.date.to_numpy(), "season": s,
                          "split": "val" if s in FC.VAL else "test", "y": b[f"y_{stat}"].to_numpy(float),
                          "group__pos": b.pos.to_numpy()})
        for name, (lam, smo, tr_) in variants.items():
            d[f"q__{name}"] = list(np.round(fit_predict(a, b, stat, cfg, priors, cols, lam, smo, tr_), 2))
        rows.append(d)
        log(f"  season {s} n={len(d)}")
    f = pd.concat(rows, ignore_index=True)
    f = f.merge(src[[c for c in src.columns if c.startswith("q__")]].reset_index(), on="event_id", how="inner")
    log(f"rows after join with source predictions: {len(f)}")
    f.to_parquet(C.RES / f"{EID[stat]}_preds_all.parquet")
    models = ["baseline", "qgb", "mc", "blend", "aqr", "lqr"]
    loss = lambda d, n: M.quantile_crps_each(d.y.to_numpy(float), np.stack(d["q__" + n].to_numpy()), TAUS)
    tt = f[f.split == "test"]
    days = C.day_of(tt.event_time)
    mean_loss = {n: float(loss(tt, n).mean()) for n in models}
    ref = mean_loss["blend"]
    res = {}
    for b in ("baseline", "qgb", "mc", "blend"):
        res[b] = C.compare(loss(tt, "aqr"), loss(tt, b), days, 0.01 * mean_loss[b])
    res["lqr_vs_blend"] = C.compare(loss(tt, "lqr"), loss(tt, "blend"), days, 0.01 * ref)
    prim = res["blend"]
    relative = {k: v["mean"] / mean_loss["blend"] for k, v in res.items()}
    non_inf = bool(prim["ci95"][1] < 0.01 * ref)
    vv = f[f.split == "val"]
    val_loss = {n: float(loss(vv, n).mean()) for n in models}
    cover = {n: {lvl: float(np.mean((tt.y.to_numpy() >= np.stack(tt["q__" + n])[:, lo]) & (tt.y.to_numpy() <= np.stack(tt["q__" + n])[:, 8 - lo])))
                 for lvl, lo in ((50, 3), (80, 2), (95, 0))} for n in models}
    summary = {"stat": stat, "best_config": best, "lambda_on_grid_edge": edge, "test_crps": mean_loss, "val_crps": val_loss,
               "aqr_minus": res, "relative_to_blend": relative, "non_inferior_within_1pct": non_inf,
               "coverage_test": cover, "n_test": len(tt), "n_val": len(vv)}
    C.jdump(summary, C.RES / f"{EID[stat]}_summary.json")
    keepcols = ["event_id", "event_time", "season", "split", "y", "group__pos"] + [f"q__{n}" for n in models]
    desc = {"baseline": "Phase II tuned empirical-quantile baseline", "qgb": "Phase II quantile xgboost",
            "mc": "Phase II NB workload x efficiency Monte Carlo", "blend": "Phase II qgb+mc blend (lab primary)",
            "aqr": f"additive penalised quantile regression lambda={best[0]} smooth={best[1]} transform={best[2]}",
            "lqr": "linear (near-unpenalised) quantile regression, same transform"}
    meta = {"id": EID[stat], "sport": "nfl", "title": f"Additive quantile regression vs boosted/MC: {spec[1]} given playing",
            "hypothesis_ids": ["MATH-H14"], "task": "quantile", "quantile_levels": FC.QS,
            "dataset": {"sources": srcmeta["dataset"]["sources"], "n_train": None, "n_val": len(vv), "n_test": len(tt),
                        "train_period": "walk-forward all earlier seasons from 2013", "val_period": "2018-2021",
                        "test_period": "2022-2026 (previously examined seasons)"},
            "models": {k: {"description": v, "params": {}, "complexity": "low" if k in ("baseline", "lqr") else "medium"}
                       for k, v in desc.items()},
            "baseline": "blend", "primary": "aqr", "status": prim["status"], "n_variants_tried": len(GRID) + 1,
            "selection_data": "validation 2018-2021 walk-forward only", "min_effect": 0.01 * ref,
            "interpretation": (f"Test quantile-CRPS aqr minus blend {prim['mean']:+.4f} [{prim['ci95'][0]:+.4f}, "
                               f"{prim['ci95'][1]:+.4f}] ({100*relative['blend']:+.2f}% of blend); "
                               f"vs qgb {res['qgb']['mean']:+.4f}, vs mc {res['mc']['mean']:+.4f}, vs baseline {res['baseline']['mean']:+.4f}. "
                               f"Non-inferior within 1%: {non_inf}. Test means " + ", ".join(f"{k} {v:.3f}" for k, v in mean_loss.items())),
            "weaknesses": "Same features as the Phase II models; QR extrapolation in tails; rows restricted to those present in the source experiment; test seasons previously examined; quantile-CRPS uses nine levels.",
            "next_action": "If it matches, use as the cheap strong baseline for Phase III workload work.",
            "ablations": [{"removed": "spline terms and penalty", "model": "lqr", "note": "compare with aqr"}],
            "run_command": f"uv run python -m labs.mathematics.phase3.exp_qr_nfl {stat}"}
    C.save_experiment(meta, f[keepcols])
    log(f"{EID[stat]} {prim['status']} {prim['mean']:+.4f} {prim['ci95']} rel {relative['blend']:+.4f}")
    log(str(mean_loss))


if __name__ == "__main__":
    main(sys.argv[1])
