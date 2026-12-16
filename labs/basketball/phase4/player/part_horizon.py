"""BB-E64 forecast horizon for participation: same learner/config, report information as of H hours before tip.
usage: part_horizon.py val|test   (horizons 1,3,6,12,24,36; frames 6/24 are Phase II's (read only), others built by build_horizons)."""
import json, sys
import numpy as np, pandas as pd
from labs.basketball.phase2 import research as R
from labs.basketball.phase4.player import common as C
from apex.metrics import log_loss

HS = [1, 3, 6, 12, 24, 36]
REPL = ["status", "submitted", "vac", "newvac", "opp_vac", "vac_use", "newvac_use", "team_qmin", "pos_newvac", "opp_newvac", "rank", "q_prior"]


def horizon_table(f, h):
    if h == 1:
        return f
    path = C.OUT / f"frame_h{h}.parquet"
    fr = pd.read_parquet(C.PROCESSED / "basketball" / "phase2" / f"research_frame_h{h}.parquet") if h in (6, 24) else pd.read_parquet(path)
    k = ["game_id", "athlete_id"]
    x = fr[k + REPL].drop_duplicates(k)
    m = f[k + ["team_id"]].merge(x, on=k, how="left")
    g = f[k].copy()
    team = fr.groupby(["game_id", "team_id"])[["submitted", "vac", "newvac", "opp_vac", "vac_use", "newvac_use", "team_qmin"]].mean().reset_index()
    team_sub = fr.groupby(["game_id", "team_id"]).submitted.max().rename("sub_team").reset_index()
    m = m.merge(team_sub, on=["game_id", "team_id"], how="left")
    g2 = f.copy()
    miss = m.status.isna().to_numpy()
    for c in REPL:
        v = m[c].to_numpy(float)
        if c == "status":
            v = np.where(miss, 0.0, v)
        elif c == "submitted":
            v = np.where(miss, np.nan_to_num(m.sub_team.to_numpy(float), nan=0.0), v)
        else:
            tmp = m[["game_id", "team_id"]].merge(team[["game_id", "team_id", c]] if c in team.columns else team[["game_id", "team_id"]].assign(**{c: np.nan}), on=["game_id", "team_id"], how="left")[c].to_numpy(float)
            v = np.where(miss, np.where(np.isnan(tmp), np.nanmedian(v), tmp), v)
        g2[c] = v
    g2["team_qmin_oth"] = g2.team_qmin - g2.em1 * g2.q_prior
    for i in range(1, 6):
        g2[f"st{i}"] = (g2.status.to_numpy() == i).astype(np.int8)
    ebc = np.stack([f[f"eb_c{c}"].to_numpy() for c in range(6)], 1)
    g2["eb_c"] = ebc[np.arange(len(f)), np.clip(g2.status.to_numpy(int), 0, 5)]
    return g2


def main(stage):
    f = C.load(); y = f.played.to_numpy()
    cfg = json.load(open(C.OUT / "frozen_part.json"))["full"]
    cols = C.cols_of(C.ALL)
    seasons = C.VAL if stage == "val" else C.TEST
    base_models = {}
    for h in HS:
        if h not in (1, 6, 24) and not (C.OUT / f"frame_h{h}.parquet").exists():
            print("missing frame", h); continue
        g = horizon_table(f, h)
        X = g[cols].to_numpy(np.float32); st = g.status.to_numpy()
        for s in seasons:
            path = C.OUT / f"hor_{stage}_{h}_{s}.npy"
            tr = ((f.season >= 2019) & (f.season < s)).to_numpy(); te = (f.season == s).to_numpy()
            if not path.exists():
                p = C.clf(cfg).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                p = np.where(st[te] == 1, np.minimum(p, 0.01), p)
                np.save(path, p.astype(np.float32))
                print(stage, h, s, round(log_loss(y[te], np.clip(p, 1e-4, 1 - 1e-4)), 5), "submitted", round(g.submitted[te].mean(), 3), flush=True)
            # mismatch: model trained at h=1, applied to horizon-h features
            if h != 1:
                mp = C.OUT / f"hor_{stage}_mismatch{h}_{s}.npy"
                if not mp.exists():
                    X1 = f[cols].to_numpy(np.float32)
                    mdl = base_models.get(s) or C.clf(cfg).fit(X1[tr], y[tr]); base_models[s] = mdl
                    p = mdl.predict_proba(X[te])[:, 1]; p = np.where(st[te] == 1, np.minimum(p, 0.01), p)
                    np.save(mp, p.astype(np.float32))


if __name__ == "__main__":
    main(sys.argv[1])
