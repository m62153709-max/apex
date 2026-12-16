"""BB-E60 minutes information ablation (conditional on playing, and unconditional with the frozen BB-E19 participation OOF p).
usage: min_ablate.py val|test.  Model classes: gbm (boosted mean) and ridge; same distribution layer for all
(empirical residual quantiles by prediction bin, residuals from a time-ordered holdout season s-1)."""
import json, sys, time
import numpy as np, pandas as pd
from apex.metrics import quantile_crps_each
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase3.minutes import data as D
from labs.basketball.phase4.player import common as C

L9 = np.array([.025, .05, .1, .25, .5, .75, .9, .95, .975])
LV = (np.arange(39) + 1) / 40
BINS = 12
SETS = {k: [g for g in v if g not in ("EB", "EBC")] for k, v in C.SETS.items() if "EB" not in k}   # EB features are participation-only
# note: drop_STATUS still removes STATUS (EBC not present); noreport = all but STATUS, VAC
RIDGE = {"A": 3.0, "B": 30.0}


def fit_predict(kind, cfg, X, y, tr, preds_for):
    if kind == "gbm":
        m = C.reg(cfg).fit(X[tr], y[tr])
        return [np.clip(m.predict(X[i]), 0.5, 58) for i in preds_for]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = lambda a: np.column_stack([np.ones(len(a)), (a - mu) / sd])
    A = Z(X[tr]).T @ Z(X[tr]) + RIDGE[cfg] * np.diag([0] + [1] * X.shape[1])
    w = np.linalg.solve(A, Z(X[tr]).T @ y[tr])
    return [np.clip(Z(X[i]) @ w, 0.5, 58) for i in preds_for]


def one(f, X, y, kind, cfg, s, p_oof, keep):
    pl = (f.played.to_numpy() == 1)
    tr_all = ((f.season >= 2019) & (f.season < s)).to_numpy() & pl
    tr_q = ((f.season >= 2019) & (f.season < s - 1)).to_numpy() & pl      # for residual layer
    hold = (f.season == s - 1).to_numpy() & pl
    te = (f.season == s).to_numpy() & keep
    (m_h,) = fit_predict(kind, cfg, X, y, tr_q, [hold])
    (m_te,) = fit_predict(kind, cfg, X, y, tr_all, [te])
    edges = np.quantile(m_h, np.linspace(0, 1, BINS + 1))[1:-1]
    res = y[hold] - m_h
    b_h = np.digitize(m_h, edges)
    q = np.stack([np.quantile(res[b_h == i], LV) for i in range(BINS)])
    b_te = np.digitize(m_te, edges)
    nodes = np.sort(np.clip(m_te[:, None] + q[b_te], 0.0, 58), axis=1)                     # (n,39) conditional quantile function
    yt = y[te]; p = p_oof[te]; played = pl[te]
    qc = np.stack([np.array([np.interp(l, LV, row) for l in L9]) for row in nodes[: 0]]) if False else None
    # conditional quantiles at L9 (vectorised interpolation)
    idx = np.clip(np.searchsorted(LV, L9), 1, len(LV) - 1)
    w = (L9 - LV[idx - 1]) / (LV[idx] - LV[idx - 1])
    qc = nodes[:, idx - 1] * (1 - w) + nodes[:, idx] * w
    qc = np.sort(np.where(L9 < LV[0], nodes[:, [0]], np.where(L9 > LV[-1], nodes[:, [-1]], qc)), axis=1)
    cond = np.full(te.sum(), np.nan); cond[played] = quantile_crps_each(yt[played], qc[played], L9)
    # unconditional quantiles with atom 1-p at zero
    qu = np.zeros((len(yt), len(L9)))
    for k, tau in enumerate(L9):
        u = np.clip((tau - (1 - p)) / np.maximum(p, 1e-9), 0, 1)
        qq = np.array([np.interp(a, LV, r) for a, r in zip(u, nodes)])
        qu[:, k] = np.where(tau <= 1 - p, 0.0, qq)
    unc = quantile_crps_each(yt, qu, L9)
    cov_c = ((yt >= np.array([np.interp(.1, LV, r) for r in nodes])) & (yt <= np.array([np.interp(.9, LV, r) for r in nodes])))[played].mean()
    mae = np.abs(yt[played] - m_te[played]).mean()
    return np.where(te)[0], cond, unc, float(cov_c), float(mae), qc.astype(np.float32), qu.astype(np.float32)


def main(stage):
    f = C.load(); y = f["min"].to_numpy(float)
    oof = pd.read_parquet(D.P3 / "play_oof.parquet"); p = oof.set_index("key").p.reindex(f.key).to_numpy()
    seasons = C.VAL if stage == "val" else C.TEST
    chosen = json.load(open(C.OUT / "frozen_min.json")) if stage == "test" else None
    keep = np.zeros(len(f), bool)
    for s in range(2019, 2028):
        m = (f.season == s).to_numpy(); k = one_row_per_player(f[m]); ii = np.where(m)[0]; keep[ii[k]] = True
    for name, groups in SETS.items():
        X = f[C.cols_of(groups)].to_numpy(np.float32)
        for kind in ("gbm", "ridge"):
            for cfg in ((list(C.CFG_REG) if kind == "gbm" else list(RIDGE)) if stage == "val" else [chosen[f"{name}|{kind}"]]):
                for s in seasons:
                    path = C.OUT / f"min_{stage}_{name}_{kind}_{cfg}_{s}.npz"
                    if path.exists():
                        continue
                    t = time.time()
                    idx, cond, unc, cov, mae, qc, qu = one(f, X, y, kind, cfg, s, p, keep)
                    np.savez(path, idx=idx, cond=cond, unc=unc, cov=cov, mae=mae, qc=qc, qu=qu)
                    print(stage, name, kind, cfg, s, "cond", round(np.nanmean(cond), 4), "unc", round(unc.mean(), 4), "mae", round(mae, 3), round(time.time() - t), flush=True)
    if stage == "val":
        ch, res = {}, {}
        for name in SETS:
            for kind in ("gbm", "ridge"):
                sc = {cfg: float(np.mean([np.nanmean(np.load(C.OUT / f"min_val_{name}_{kind}_{cfg}_{s}.npz")["cond"]) for s in C.VAL])) for cfg in (C.CFG_REG if kind == "gbm" else RIDGE)}
                res[f"{name}|{kind}"] = sc; ch[f"{name}|{kind}"] = min(sc, key=sc.get)
        json.dump(ch, open(C.OUT / "frozen_min.json", "w")); json.dump(res, open(C.OUT / "val_min.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
