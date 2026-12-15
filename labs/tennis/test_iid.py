"""The iid estimators must return about zero on simulated iid points with heterogeneous servers."""
import numpy as np
import pandas as pd

from labs.tennis import iid


def synthetic(n_matches=600, seed=3):
    rng = np.random.default_rng(seed)
    rows, gid = [], 0
    for m in range(n_matches):
        ps = rng.normal(0.62, 0.06, 2)
        for g in range(22):
            who = g % 2
            s = r = 0
            gid += 1
            while not (max(s, r) >= 4 and abs(s - r) >= 2):
                w = int(rng.random() < ps[who])
                rows.append((m, f"p{who}", w, r >= 3 and r > s, False, gid))
                s += w
                r += 1 - w
    return pd.DataFrame(rows, columns=["match_id", "server", "y", "bp", "tiebreak", "game_id"])


def test_no_effect_under_iid():
    out = iid.effects(synthetic(), 100)
    for k in ("momentum", "break_point"):
        assert abs(out[k]["effect"]) < 0.012, (k, out[k])
