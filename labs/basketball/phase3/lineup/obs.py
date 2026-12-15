"""Stint observation tables and monthly Gram matrices for RAPM.
Observation (one per stint per side): y = 100 * points / possessions of the offence, weight w = possessions.
Design columns: offence player i -> i, defence player j -> P + j, home-offence sign -> 2P, intercept -> 2P+1."""
import pickle

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from labs.basketball.phase3.lineup.stints import OUT

FIRST = 2018
LAST = 2027
MAXERR = 3.0


def load_stints():
    parts, quality = [], []
    for s in range(FIRST, LAST + 1):
        parts.append(pd.read_parquet(OUT / f"stints_{s}.parquet"))
        quality.append(pd.read_parquet(OUT / f"validation_{s}.parquet"))
    st, q = pd.concat(parts, ignore_index=True), pd.concat(quality, ignore_index=True)
    bad_lineups = st.groupby("game_id").apply(lambda d: (~(d.ok_home & d.ok_away)).any(), include_groups=False)
    good = set(q.game_id[q.max_min_err <= MAXERR]) - set(bad_lineups.index[bad_lineups])
    st = st[st.game_id.isin(good)].copy()
    st["month"] = pd.to_datetime(st.date).dt.strftime("%Y-%m")
    return st, q


def build():
    st, q = load_stints()
    ids = np.unique(st[[f"{s}{j}" for s in "ha" for j in range(1, 6)]].to_numpy())
    P = len(ids)
    pos = {a: i for i, a in enumerate(ids)}
    hp = np.vectorize(pos.get)(st[[f"h{j}" for j in range(1, 6)]].to_numpy())
    ap = np.vectorize(pos.get)(st[[f"a{j}" for j in range(1, 6)]].to_numpy())
    n = len(st)
    # home offence obs
    def side(off, de, pts, poss, sign):
        m = poss.to_numpy() >= 0.5
        r = np.flatnonzero(m)
        rows = np.repeat(np.arange(len(r)), 12)
        cols = np.concatenate([off[r], de[r] + P, np.full((len(r), 1), 2 * P), np.full((len(r), 1), 2 * P + 1)], axis=1).ravel()
        vals = np.concatenate([np.ones((len(r), 10)), np.full((len(r), 1), sign), np.ones((len(r), 1))], axis=1).ravel()
        X = csr_matrix((vals, (rows, cols)), shape=(len(r), 2 * P + 2))
        return X, 100.0 * pts.to_numpy()[r] / poss.to_numpy()[r], poss.to_numpy()[r], r
    Xh, yh, wh, rh = side(hp, ap, st.pts_h, st.poss_h, 1.0)
    Xa, ya, wa, ra = side(ap, hp, st.pts_a, st.poss_a, -1.0)
    from scipy.sparse import vstack
    X = vstack([Xh, Xa]).tocsr()
    y = np.concatenate([yh, ya])
    w = np.concatenate([wh, wa])
    meta = pd.concat([st.iloc[rh][["game_id", "season", "month", "date"]].assign(side="h"),
                      st.iloc[ra][["game_id", "season", "month", "date"]].assign(side="a")], ignore_index=True)
    return ids, X, y, w, meta, st


def monthly(ids, X, y, w, meta):
    out = {}
    for m, idx in meta.groupby("month").indices.items():
        Xm = X[idx]
        W = Xm.T.multiply(w[idx]).tocsr()
        out[m] = {"G": (W @ Xm).tocsr(), "b": W @ y[idx], "sw": float(w[idx].sum()), "swy": float((w[idx] * y[idx]).sum()),
                  "swy2": float((w[idx] * y[idx] ** 2).sum()), "idx": idx}
    return out


if __name__ == "__main__":
    ids, X, y, w, meta, st = build()
    print("players", len(ids), "obs", X.shape, "games", meta.game_id.nunique(), "poss/obs", w.mean())
    mo = monthly(ids, X, y, w, meta)
    with open(OUT / "obs_monthly.pkl", "wb") as f:
        pickle.dump({"ids": ids, "X": X, "y": y, "w": w, "meta": meta, "monthly": mo}, f, protocol=4)
    print("months", len(mo), "weighted mean y", (w * y).sum() / w.sum(), "weighted var", (w * (y - (w * y).sum() / w.sum()) ** 2).sum() / w.sum())
    print(meta.groupby("season").game_id.nunique().to_dict())
