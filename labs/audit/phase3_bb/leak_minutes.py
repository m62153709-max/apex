"""Leakage perturbation for bb_minutes Phase III features (Kalman role state, workload, EB participation rates).
Randomise minutes / played of every game tipping at or after T; features of rows tipping up to and including the first
tip at T must be unchanged, and an unperturbed recomputation must reproduce the cached features.
`OMP_NUM_THREADS=1 uv run python -m labs.audit.phase3_bb.leak_minutes`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labs.basketball.phase3.minutes import data as D, features as FE, play as PL

T = pd.Timestamp("2025-12-15T00:00Z")
OUT = Path("labs/audit/phase3_bb/leak_minutes.json")


def main():
    f = pd.read_parquet(D.P3 / "feat_h1.parquet")
    log = D.player_log().reset_index(drop=True)
    tipf = pd.to_datetime(f.tip, utc=True)
    first = tipf[tipf >= T].min()
    sub = f[tipf <= first].copy()
    kcols = ["kf_m", "kf_P", "w3", "w7", "g7", "dsince", "b2b"]
    base = sub.drop(columns=kcols)
    rng = np.random.default_rng(5)
    res = {"first_tip_after_T": str(first), "rows_checked": int(len(sub))}

    def feats(lg, f_):
        ks = D.kalman_states(lg, FE.KF["q"], FE.KF["r"], FE.KF["kappa"], FE.KF["clip"])
        k = D.attach_kalman(f_, ks, FE.KF["q"], FE.KF["kappa"])
        w = D.workload(f_, lg)
        return pd.concat([k, w], axis=1).reindex(f_.index)

    a = feats(log, base)
    res["reproduce_cached_max_abs"] = {c: float(np.nanmax(np.abs(a[c].to_numpy(float) - sub[c].to_numpy(float)))) for c in kcols}
    lp = log.copy()
    late = pd.to_datetime(lp.tip, utc=True) >= T
    lp.loc[late, "minutes"] = rng.permutation(lp.loc[late, "minutes"].to_numpy())
    lp.loc[late, "starter"] = rng.permutation(lp.loc[late, "starter"].to_numpy())
    b = feats(lp, base)
    res["perturbed_kalman_workload_max_abs"] = {c: float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in kcols}
    res["n_perturbed_log_rows"] = int(late.sum())
    print(res, flush=True)
    # EB participation rates: permute outcomes of late rows
    ff = f.reset_index(drop=True)
    e0 = PL.eb_features(ff)
    ff2 = ff.copy()
    lt = pd.to_datetime(ff2.tip, utc=True) >= T
    ff2.loc[lt, "played"] = rng.permutation(ff2.loc[lt, "played"].to_numpy())
    e1 = PL.eb_features(ff2)
    m = (pd.to_datetime(ff.tip, utc=True) <= first).to_numpy()
    res["eb_max_abs_diff_rows_up_to_first_tip"] = {c: float(np.nanmax(np.abs(e0.loc[m, c].to_numpy(float) - e1.loc[m, c].to_numpy(float)))) for c in e0}
    res["eb_max_abs_diff_rows_after"] = float(np.nanmax(np.abs(e0.loc[~m, "eb_c"].to_numpy(float) - e1.loc[~m, "eb_c"].to_numpy(float))))
    print(res, flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
