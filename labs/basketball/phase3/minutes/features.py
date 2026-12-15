"""Feature table for the minutes workstream: Phase II frame + Kalman role state + workload + EB player/status rates.
KF parameters were chosen on validation seasons 2023-24 (grid in STATE.md): q=3, r=40, kappa=3, clip=2.5."""
import numpy as np
import pandas as pd

from labs.basketball.phase3.minutes import data as D

KF = dict(q=3.0, r=40.0, kappa=3.0, clip=2.5)


def build(h=1):
    path = D.P3 / f"feat_h{h}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    f = D.frame(h).reset_index(drop=True)
    log = D.player_log()
    ks = D.kalman_states(log, KF["q"], KF["r"], KF["kappa"], KF["clip"])
    f = pd.concat([f, D.attach_kalman(f, ks, KF["q"], KF["kappa"]).reindex(f.index)], axis=1)
    f = pd.concat([f, D.workload(f, log)], axis=1)
    f["absm"] = f.exp_margin.abs()
    f["key"] = f.game_id.astype("int64") * 10_000_000 + f.athlete_id.astype("int64") % 10_000_000
    f.to_parquet(path, index=False)
    return f


if __name__ == "__main__":
    f = build(1)
    print(f.shape, f[["kf_m", "kf_P", "w3", "w7", "g7", "dsince", "b2b"]].describe().T)
