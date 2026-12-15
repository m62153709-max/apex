"""Audit batch two: is the NFL player-distribution baseline strong? NFL-E12..E19.

Own challenger to the lab's primary: blend (Vincentisation) of the lab's tuned baseline quantiles with the player's OWN
empirical quantiles over his last N games played (weights chosen on validation only, never on test). Built from raw
nflverse snap and stat files, not from the lab's table. If the lab's primary still beats this strengthened baseline on
test, the gain is not an artefact of a weak baseline.

  uv run python -m labs.audit.phase2.nfl_strong_baseline -> labs/audit/phase2/nfl_strong_baseline.json
"""
import json

import numpy as np
import pandas as pd

from apex import ROOT
from labs.audit.phase2.b2_rescore import boot
from labs.football.phase2 import common as C, table as T

HERE = ROOT / "labs" / "audit" / "phase2"
EXP = {"NFL-E12": "pass_yds", "NFL-E13": "rush_yds", "NFL-E14": "rec_yds", "NFL-E15": "rec", "NFL-E16": "targets",
       "NFL-E17": "carries", "NFL-E18": "pass_att", "NFL-E19": "snaps"}
Q = np.array(C.QS)
N_HIST = (4, 8, 16)
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)


def pinball(y, q):
    d = y[:, None] - q
    return 2 * np.mean(np.maximum(Q * d, (Q - 1) * d), axis=1)


def main():
    g = C.load_games()
    kick = g.set_index("game_id").kick
    snap = C.snaps()
    snap = snap[snap.offense_snaps > 0][["game_id", "gsis_id", "offense_snaps"]]
    st = T.load_stats().rename(columns={"player_id": "gsis_id"})
    hist = snap.merge(st, on=["game_id", "gsis_id"], how="left").fillna(0.0).rename(columns={"offense_snaps": "snaps"})
    hist["kick"] = hist.game_id.map(kick.map(lambda t: t.value))
    hist = hist.dropna(subset=["kick"]).sort_values("kick")
    out = {}
    for eid, stat in EXP.items():
        meta = json.loads((ROOT / "research" / "experiments" / f"{eid}.json").read_text())
        df = pd.read_parquet(ROOT / "artifacts" / "predictions" / f"{eid}.parquet").reset_index(drop=True)
        gid = df.event_id.str.split(":p").str[0]
        pid = df.event_id.str.split(":p").str[1]
        k = gid.map(kick.map(lambda t: t.value))
        by = {p: (d.kick.to_numpy(), d[stat].to_numpy(float)) for p, d in hist.groupby("gsis_id")}
        qb = np.stack(df["q__baseline"].to_numpy()).astype(float)
        qp = np.stack(df["q__" + meta["primary"]].to_numpy()).astype(float)
        y = df.y.to_numpy(float)
        res = {}
        for n in N_HIST:
            own = np.full((len(df), len(Q)), np.nan)
            for i, (p, kk) in enumerate(zip(pid, k)):
                if p not in by:
                    continue
                kv, v = by[p]
                j = np.searchsorted(kv, kk, side="left")
                h = v[max(0, j - n):j]
                if len(h) >= 3:
                    own[i] = np.quantile(h, Q)
            have = np.isfinite(own).all(1)
            val = (df.split == "val").to_numpy() & have
            score = {w: float(pinball(y[val], w * own[val] + (1 - w) * qb[val]).mean()) for w in W_GRID}
            w = min(score, key=score.get)
            res[n] = (w, score[w], own, have)
        n = min(res, key=lambda m: res[m][1])
        w, _, own, have = res[n]
        mix = np.where(have[:, None], w * own + (1 - w) * qb, qb)
        te = (df.split == "test").to_numpy()
        day = pd.to_datetime(df.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        Lb, Lm, Lp = pinball(y, qb), pinball(y, mix), pinball(y, qp)
        out[eid] = {"stat": stat, "n_hist": n, "weight_on_own_history": w,
                    "share_rows_with_history": float(have[te].mean()),
                    "test_crps": {"lab_baseline": float(Lb[te].mean()), "strengthened_baseline": float(Lm[te].mean()),
                                  "primary": float(Lp[te].mean())},
                    "strengthened_minus_lab_baseline": boot((Lm - Lb)[te], day[te]),
                    "primary_minus_strengthened": boot((Lp - Lm)[te], day[te]),
                    "primary_minus_lab_baseline": boot((Lp - Lb)[te], day[te])}
        r = out[eid]
        print(eid, stat, "n", n, "w", w, "base %.4f strong %.4f prim %.4f" % (
            r["test_crps"]["lab_baseline"], r["test_crps"]["strengthened_baseline"], r["test_crps"]["primary"]),
              "prim-strong %+.4f [%+.4f,%+.4f]" % (r["primary_minus_strengthened"]["mean"],
                                                    r["primary_minus_strengthened"]["lo"],
                                                    r["primary_minus_strengthened"]["hi"]), flush=True)
    (HERE / "nfl_strong_baseline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
