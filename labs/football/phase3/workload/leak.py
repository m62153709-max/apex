"""Leakage test: permute every outcome after a cutoff and confirm all pre-cutoff state/features are unchanged."""
import json
import numpy as np
import pandas as pd
from labs.football.phase2 import common as C
from labs.football.phase3.workload import data as D

def main():
    cut = pd.Timestamp("2023-10-01", tz="UTC")
    g = C.load_games()
    s, tot = D.load_logs()
    L0 = D.player_log(g, s, tot)
    L1 = L0.copy()
    post = (L1.kick >= cut).to_numpy()
    rng = np.random.default_rng(1)
    for c in D.RS + ["T_att", "T_car", "T_tgt", "snaps", "snap_pct", "tgt_share", "car_share", "att_share"]:
        v = L1[c].to_numpy().copy(); v[post] = rng.permutation(v[post]); L1[c] = v
    S0, S1 = D.add_states(L0), D.add_states(L1)
    pre = ~post
    sc = [c for c in S0.columns if "_h" in c or c.startswith("d_")]
    bad = [c for c in sc if not np.allclose(S0.loc[pre, c].to_numpy(float), S1.loc[pre, c].to_numpy(float), equal_nan=True)]
    t = pd.read_parquet(D.OUT / "table_p2.parquet")
    t = t[~((t.season == 2026) & (t.week == 14))]
    tot1 = tot.copy(); m = tot1.game_id.map(g.set_index("game_id").kick) >= cut
    for c in [c for c in tot1.columns if c.startswith("T_")]:
        v = tot1[c].to_numpy().copy(); v[m.to_numpy()] = rng.permutation(v[m.to_numpy()]); tot1[c] = v
    a, b = D.team_games(t, tot), D.team_games(t, tot1)
    fc = [c for c in a.columns if c.startswith(("own_", "allow_"))]
    k = (a.kick < cut).to_numpy()
    bad_tg = [c for c in fc if not np.allclose(a.loc[k, c].to_numpy(float), b.loc[k, c].to_numpy(float))]
    # rows attach: first-post-cutoff rows may use the last pre-cutoff state only
    A0, A1 = D.attach(t, S0), D.attach(t, S1)
    r = t[["event_id", "kick"]].merge(A0, on="event_id").merge(A1, on="event_id", suffixes=("_0", "_1"))
    rk = (r.kick < cut)
    bad_rows = [c[:-2] for c in r.columns if c.endswith("_0") and not np.allclose(r.loc[rk, c].to_numpy(float), r.loc[rk, c[:-2] + "_1"].to_numpy(float), equal_nan=True)]
    out = {"state_cols_changed": bad, "team_cols_changed": bad_tg, "row_cols_changed": bad_rows,
           "n_pre_rows": int(rk.sum()), "n_state_cols": len(sc)}
    (D.OUT / "leak_test.json").write_text(json.dumps(out, indent=1)); print(out)

if __name__ == "__main__":
    main()
