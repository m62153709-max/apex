"""Shared Elo, fitting and saving helpers for the intelligence experiments."""
import itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

def elo(g, k, hfa, carry):
    """g sorted by time with home, away, season, neutral, margin (NaN = unplayed). Returns pre-game diff."""
    r, season, out = {}, None, np.empty(len(g))
    for i, x in enumerate(g.itertuples()):
        if x.season != season:
            r = {t: 1500 + carry * (v - 1500) for t, v in r.items()}
            season = x.season
        h, a = r.get(x.home, 1500.0), r.get(x.away, 1500.0)
        d = h - a + (0 if x.neutral else hfa)
        out[i] = d
        if np.isfinite(x.margin):
            s = 1.0 if x.margin > 0 else (0.0 if x.margin < 0 else 0.5)
            e = 1 / (1 + 10 ** (-d / 400))
            mult = np.log1p(abs(x.margin)) * 2.2 / (2.2 + 0.001 * (d if s >= e else -d))
            r[x.home] = h + k * max(mult, 0.5) * (s - e)
            r[x.away] = a - k * max(mult, 0.5) * (s - e)
    return out

def tune_elo(g, train_mask, ks, hfas, carries=(0.5, 0.67, 0.8)):
    """Pick Elo parameters by log loss on training games only."""
    best = None
    m = train_mask.to_numpy() & (g.margin.to_numpy() != 0)
    y = (g.margin.to_numpy()[m] > 0).astype(float)
    for k, h, c in itertools.product(ks, hfas, carries):
        p = 1 / (1 + 10 ** (-elo(g, k, h, c)[m] / 400))
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if best is None or ll < best[0]:
            best = (ll, k, h, c)
    return {"k": best[1], "hfa": best[2], "carry": best[3]}

def predict(g, specs, task, splits):
    """specs {name: [columns]}. val is predicted from a train fit; test from a train+val fit."""
    y = (g.margin > 0).astype(float) if task == "binary" else g.margin.astype(float)
    ok = (g.margin != 0) if task == "binary" else pd.Series(True, index=g.index)
    out = []
    for split, fit_splits in (("val", ["train"]), ("test", ["train", "val"])):
        if split not in splits:
            continue
        tr = g.split.isin(fit_splits) & ok
        te = (g.split == split) & ok
        d = g.loc[te, ["event_id", "event_time", "season", "split"]].copy()
        d["y"] = y[te]
        for name, cols in specs.items():
            if task == "binary":
                m = LogisticRegression(C=10.0, max_iter=5000).fit(g.loc[tr, cols], y[tr])
                d["p__" + name] = m.predict_proba(g.loc[te, cols])[:, 1]
            else:
                m = Ridge(alpha=1.0).fit(g.loc[tr, cols], y[tr])
                d["mu__" + name] = m.predict(g.loc[te, cols])
                d["sigma__" + name] = float(np.std(y[tr] - m.predict(g.loc[tr, cols]), ddof=len(cols) + 1))
        out.append(d)
    return pd.concat(out, ignore_index=True)
