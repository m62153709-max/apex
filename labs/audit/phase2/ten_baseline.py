"""Are the TEN-E13..E16 baselines fair? `uv run python -m labs.audit.phase2.ten_baseline`

The lab's primary uses the full logistic win probability (logit_ss) and serve strengths; its baseline uses only the
Elo win probability and surface. Auditor's baseline: the same kind of historical lookup / simple logistic, given the
SAME win probability plus one serve-level number (spa + spb from the Phase I feature table). Bin counts and shrinkage
chosen on 2021-2023 (fit 2005-2020), then refit on 2005-2023 and scored on test. Written after the lab results."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from labs.audit.stats import cluster_test, logloss
from labs.audit.phase2.b1_rescore import losses
from labs.tennis import common as C
from labs.tennis.phase2 import experiments as E, model as P


def pmf_hist(games):
    return np.bincount(np.minimum(games, P.K - 1), minlength=P.K).astype(float)


def lookup(t, p, fit, te, nc, nl, shrink):
    close = np.abs(p - 0.5)
    level = (t.spa + t.spb).to_numpy(float)
    bc = np.searchsorted(np.quantile(close[fit], np.linspace(0, 1, nc + 1)[1:-1]), close)
    bl = np.searchsorted(np.quantile(level[fit], np.linspace(0, 1, nl + 1)[1:-1]), level)
    games = t.games.to_numpy()
    bo, surf = t.best_of.to_numpy(), t.surface.to_numpy()
    gf, bcf, blf, bof, sf = games[fit].astype(int), bc[fit], bl[fit], bo[fit], surf[fit]
    cache, out = {}, []
    for i in np.flatnonzero(te):
        k = (bc[i], bl[i], bo[i], surf[i])
        if k not in cache:
            par = (bcf == k[0]) & (bof == k[2])
            mid = par & (blf == k[1])
            base = pmf_hist(gf[par])
            base /= base.sum()
            m = (pmf_hist(gf[mid]) + shrink * base) / (mid.sum() + shrink)
            cell = mid & (sf == k[3])
            cache[k] = (pmf_hist(gf[cell]) + shrink * m) / (cell.sum() + shrink)
        out.append(cache[k])
    return E.smooth(np.array(out))


def crps(y, pmf):
    c = np.cumsum(pmf, 1)
    return ((c - (np.arange(pmf.shape[1])[None, :] >= y[:, None])) ** 2).sum(1)


def design(t, p):
    close = np.abs(p - 0.5)
    level = (t.spa + t.spb).to_numpy(float)
    b5 = (t.best_of == 5).to_numpy(float)
    return np.column_stack([close, close ** 2, level, level * close, b5, b5 * close] +
                           [(t.surface == s).to_numpy(float) for s in ("Hard", "Clay", "Grass")])


def main():
    cfgs = json.loads(E.CFG.read_text())
    out = {}
    for tour, (eg, es) in (("atp", ("TEN-E13", "TEN-E15")), ("wta", ("TEN-E14", "TEN-E16"))):
        t, ctx = E.prepare(tour, cfgs[tour])
        ok = (t.completed & t.standard).to_numpy()
        s = t.season
        preds = {}
        for split, first in (("val", 2021), ("test", 2024)):
            p = E.fit_predict(t, E.SS_COLS, first, cfgs[tour]["c_ss"])
            fit = ok & ((s >= 2005) & (s < first)).to_numpy()
            te = ok & s.isin(C.SPLIT_YEARS[split]).to_numpy()
            y = t.games.to_numpy()[te].astype(int)
            if split == "val":
                grid = list(itertools.product((4, 8), (2, 4, 6), (20.0, 100.0, 400.0)))
                best = min(grid, key=lambda g: crps(y, lookup(t, p, fit, te, *g)).mean())
            pmf = lookup(t, p, fit, te, *best)
            dec = (t.sets == t.best_of).to_numpy(float)
            X = design(t, p)
            lr = LogisticRegression(C=1.0, max_iter=5000).fit(X[fit], dec[fit])
            preds[split] = (t.event_id.to_numpy()[te], pmf, lr.predict_proba(X[te])[:, 1])
        for eid, kind in ((eg, "games"), (es, "decider")):
            meta = json.loads(Path(f"research/experiments/{eid}.json").read_text())
            d = pd.read_parquet(f"artifacts/predictions/{eid}.parquet")
            d = d[d.split == "test"].reset_index(drop=True)
            ids, pmf, pdec = preds["test"]
            idx = pd.Series(np.arange(len(ids)), index=ids).reindex(d.event_id).to_numpy().astype(int)
            y = d.y.to_numpy(float)
            mine = crps(y.astype(int), pmf[idx]) if kind == "games" else logloss(y, pdec[idx])
            prim, base = losses(meta, d, meta["primary"]), losses(meta, d, meta["baseline"])
            day = pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d")
            c = cluster_test(prim - mine, day, n_boot=4000)
            c.update(lab_baseline=float(base.mean()), audit_baseline=float(mine.mean()), primary=float(prim.mean()),
                     by_season={int(k): float(v) for k, v in pd.Series(prim - mine).groupby(d.season).mean().items()},
                     tuning=list(best))
            out[eid] = c
            print(eid, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items()}, flush=True)
    Path("labs/audit/phase2/ten_baseline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
