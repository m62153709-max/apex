"""Re-derive the Phase II player-model ingredients (same code, same hyperparameters, walk-forward) that the
Phase II season tables did not keep: minute nodes (GBM minutes with availability), boosted per-minute rates and
NB sizes, and the tuned shrunk-EW baseline rate. Used for CONDITIONAL-on-minutes comparisons and for the shared
minutes nodes in the unconditional comparison."""
import json
import sys
import numpy as np
import pandas as pd
from labs.basketball.phase2 import research as R, models as M, learners as L, exp_player as E
from labs.basketball.phase2.data import STATS
from labs.basketball.phase3.perf.core import P3


def main(seasons):
    par = json.loads(M.PARAMS.read_text())
    f = R.frame_at(1)
    for s in seasons:
        path = P3 / f"p2ref_{s}.npz"
        if path.exists():
            continue
        te = f[f.season == s].reset_index(drop=True)
        predict = E.minute_models(f, s)
        mins = predict(te)
        pl = f[(f.season >= 2015) & (f.season < s) & (f.played == 1)].reset_index(drop=True)
        pl["mhat"] = predict(pl)["gbm"][0]
        te["mhat"] = mins["gbm"][0]
        ex_tr, ex_te = L.rate_features(pl, par), L.rate_features(te, par)
        x_tr, x_te = pd.concat([pl, ex_tr], axis=1), pd.concat([te, ex_te], axis=1)
        cols = L.boost_cols(ex_tr.columns)
        y_min = pl["min"].to_numpy(float)
        out = {"game_id": te.game_id.to_numpy(), "athlete_id": te.athlete_id.to_numpy(),
               "nodes_gbm": mins["gbm"][1].astype(np.float32), "mhat_gbm": mins["gbm"][0],
               "nodes_lin": mins["lin"][1].astype(np.float32)}
        for st in STATS:
            y = pl[st].to_numpy(float)
            d, k = par["rate"][st]
            b_tr, b_te = M.rate(pl, st, d, k, par["prior"]), M.rate(te, st, d, k, par["prior"])
            bm = L.fit_boost(x_tr[cols], y, b_tr, y_min, **E.RATE_GBM)
            out[f"boost_rate_{st}"] = L.boost_rate(bm, x_te[cols], b_te)
            out[f"boost_size_{st}"] = np.array(M.fit_size(y, L.boost_rate(bm, x_tr[cols], b_tr) * y_min))
            out[f"base_rate_{st}"] = b_te
            out[f"base_size_{st}"] = np.array(M.fit_size(y, b_tr * y_min))
        np.savez(path, **out)
        print("p2ref", s, flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2023, 2024, 2025, 2026, 2027])
