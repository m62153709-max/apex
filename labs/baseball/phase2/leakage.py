"""Leakage test: scramble every outcome on or after a cut-off date; features strictly before (and on) it must not
change. Covers PA features (rates, league, park, Statcast), participation candidates and workload."""
import json
import pickle

import numpy as np
import pandas as pd

from labs.baseball.phase2 import data as D
from labs.baseball.phase2 import participation as P
from labs.baseball.phase2 import workload as W
from labs.baseball.phase2.rates import Rates

CUT = int((pd.Timestamp("2024-07-01") - D.DAY0).days)


def main():
    with open(D.OUT2 / "pamodel.pkl", "rb") as f:
        saved = pickle.load(f)
    rng = np.random.default_rng(0)
    pa, sc = D.plate_appearances(), D.statcast_daily()
    pa2, sc2 = pa.copy(), sc.copy()
    late = pa2.day >= CUT
    pa2.loc[late, "cls"] = rng.integers(0, D.C, late.sum())
    sl = sc2.day >= CUT
    sc2.loc[sl, D.SC_STATS] = sc2.loc[sl, D.SC_STATS].to_numpy() * rng.uniform(0, 3, (sl.sum(), len(D.SC_STATS)))
    ix = pa.index[(pa.day >= CUT - 40) & (pa.day <= CUT)]
    q = pa.loc[rng.choice(ix, 20000, replace=False)].reset_index(drop=True)
    X = []
    for a, b in ((pa, sc), (pa2, sc2)):
        R = Rates(a, b)
        R.params = saved["params"]
        X.append(R.features(q, saved["model"].park_weight)[0])
    out = {"pa_features_max_abs_diff": float(np.abs(X[0] - X[1]).max())}

    g, bat, throw = D.games(), D.batting(), D.players().throw.to_dict()
    tg = P.team_games(g)
    bat2 = bat.copy()
    bl = bat2.day > CUT
    for c in ("b_pa", "b_seq", "b_lp"):
        bat2.loc[bl, c] = rng.permutation(bat2.loc[bl, c].to_numpy())
    early = set(tg.gid[tg.day <= CUT])
    cands = []
    for b in (bat, bat2):
        c = P.candidates(tg, b, throw)
        cands.append(c[c.gid.isin(early)].drop(columns="started").sort_values(["gid", "team", "id"])
                     .reset_index(drop=True))
    out["participation_identical"] = bool(cands[0].equals(cands[1]))

    pa3 = pa.copy()
    l3 = pa3.day > CUT
    pa3.loc[l3, "nump"] = 0
    pa3.loc[l3, "cls"] = 0
    feats = []
    for a in (pa, pa3):
        st = W.starts_table(tg, a)
        feats.append(st[st.day <= CUT].drop(columns=["bf", "k"]).reset_index(drop=True))
    out["workload_identical"] = bool(feats[0].equals(feats[1]))
    out["cut"] = "2024-07-01"
    json.dump(out, open(D.OUT2 / "leakage.json", "w"), indent=1)
    print(out)
    assert out["pa_features_max_abs_diff"] == 0 and out["participation_identical"] and out["workload_identical"]


if __name__ == "__main__":
    main()
