"""Audit: marginal value by SHUFFLING (test rows permuted within season-week, model fitted on real data) vs the lab's REMOVAL (refit without the group).
Recomputes the lab's ctx test quantiles from frozen config and checks they equal the saved NFL-E42..48 ctx column.
uv run python -m apex.resources run --name audit-nfl4 -- uv run python -m labs.audit.phase4.shuffle_abl"""
import json
import numpy as np, pandas as pd
from apex import ROOT
from labs.football.phase2.players import fit_bins, pred_bins
from labs.football.phase4.player import common4 as C, ctxbase as X
OUT = ROOT / "labs" / "audit" / "phase4"
IDS = {"targets": "NFL-E42", "rec": "NFL-E43", "rec_yds": "NFL-E44", "carries": "NFL-E45", "rush_yds": "NFL-E46", "pass_att": "NFL-E47", "pass_yds": "NFL-E48"}
def qloss(y, q, lv):
    lv = np.asarray(lv, float); w = np.diff(np.concatenate([[0], (lv[1:] + lv[:-1]) / 2, [1]]))
    r = y[:, None] - q; return 2 * (np.maximum(lv * r, (lv - 1) * r) * w).sum(1)
cx = X.Ctx(); R = cx.R
res = {}
for st in ["targets", "rec_yds", "pass_att", "carries"]:
    cfg, alpha, fs = X.spec(st); base_drop = X.FS[fs]
    Xf, names = C.info_matrix(R, drop=base_drop)
    mu0 = np.clip(cx.mu0(st, cfg, drop_vol=base_drop), 0.02, None)
    grp = {}
    for g in ("script", "weather", "qb", "status", "role", "absence", "rest"):
        if g in base_drop: continue
        _, n2 = C.info_matrix(R, drop=tuple(base_drop) + (g,)); grp[g] = [i for i, n in enumerate(names) if n not in n2]
    y, pos, ssn, ok = cx.y[st], cx.pos, cx.season, cx.ok[st]
    out = {g: [] for g in ["real"] + list(grp)}; yy = []; rng = np.random.default_rng(5)
    wk = (R.season.astype(str) + "_" + R.week.astype(str)).to_numpy()
    for s in C.TEST:
        tr = ok & (ssn < s) & (ssn >= 2013); te = cx.pop[st] & (ssn == s); m = tr | te
        tmp = np.full(len(R), np.nan); tmp[m] = C.corrector_fit_predict(mu0, y, Xf, tr, m, alpha)
        bins = fit_bins(tmp[tr], y[tr], pos[tr], cfg["bypos"])
        sc_ok = te & ok
        out["real"].append(pred_bins(bins, tmp[sc_ok], pos[sc_ok])); yy.append(y[sc_ok])
        for g, cols in grp.items():
            Xs = Xf.copy(); idx = np.where(sc_ok)[0]
            perm = idx.copy()
            for w in np.unique(wk[idx]):                 # permute the group's columns among rows in the same week
                ii = np.where(wk[idx] == w)[0]; perm[ii] = idx[rng.permutation(ii)]
            Xs[np.ix_(idx, cols)] = Xf[np.ix_(perm, cols)]
            # refit corrector exactly as before (real train), predict on shuffled test rows
            mm = tr | sc_ok
            t2 = np.full(len(R), np.nan); t2[mm] = C.corrector_fit_predict(mu0, y, np.where(tr[:, None], Xf, Xs), tr, mm, alpha)
            out[g].append(pred_bins(bins, t2[sc_ok], pos[sc_ok]))
    Y = np.concatenate(yy); L = {g: qloss(Y, np.vstack(v), C.Q) for g, v in out.items()}
    e = pd.read_parquet(ROOT / "artifacts" / "predictions" / f"{IDS[st]}.parquet")
    sv = qloss(e.y.to_numpy(float), np.stack(e.q__ctx.to_numpy()), C.Q).mean()
    res[st] = {"n": int(len(Y)), "ctx_recomputed": float(L["real"].mean()), "ctx_saved": float(sv),
               "shuffle_minus_real_pct": {g: float((L[g].mean() / L["real"].mean() - 1) * 100) for g in grp}}
    print(st, res[st], flush=True)
(OUT / "shuffle_abl.json").write_text(json.dumps(res, indent=1))
