"""BB-E61/E62/E63 runner: 3PA grid repair, opponent adjustment (team / position / position x role), history vs context.
usage: perf_run.py val|test   (resumable per season x stat; test runs only the variants frozen in frozen_perf.json)."""
import json, sys, time
import numpy as np, pandas as pd
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase4.player import common as C, perf_engine as E

ALLV = {   # name: (history series key, context, rpos key, decays)
    "base_old":      ("raw", "team", None, "old"),
    "base_new":      ("raw", "team", None, "new"),
    "adjT1":         ("team1", "team", None, "new"),
    "adjT05":        ("team05", "team", None, "new"),
    "ctxP300":       ("raw", "pos", "p300", "new"),
    "ctxP1500":      ("raw", "pos", "p1500", "new"),
    "ctxPR300":      ("raw", "pos", "pr300", "new"),
    "ctxPR1500":     ("raw", "pos", "pr1500", "new"),
    "ctxTP300":      ("raw", "team+pos", "p300", "new"),
    "adjP300":       ("p300", "pos", "p300", "new"),
    "adjP1500":      ("p1500", "pos", "p1500", "new"),
    "adjPR300":      ("pr300", "pos", "pr300", "new"),
    "adjPR1500":     ("pr1500", "pos", "pr1500", "new"),
    "adjT1_ctxT":    ("team1", "team", None, "new"),
}
ALLV.pop("adjT1_ctxT")


def prep(f):
    rp = {"p300": E.pos_allowance(f, 300, role_split=False), "p1500": E.pos_allowance(f, 1500, role_split=False),
          "pr300": E.pos_allowance(f, 300, role_split=True), "pr1500": E.pos_allowance(f, 1500, role_split=True)}
    return rp


def main(stage):
    f = E.load()
    keep = one_row_per_player(f)
    rp = prep(f)
    mins = f["min"].to_numpy(float)[:, None]
    smin = E.ew_pre(f, mins, E.DEC_NEW)[:, 0, :]
    names = ALLV if stage == "val" else {k: ALLV[k] for k in json.load(open(C.OUT / "frozen_perf.json"))["variants"]}
    seasons = C.VAL if stage == "val" else C.TEST
    for stat in E.STATS:
        y = f[stat].to_numpy(float)[:, None]
        adj = {"raw": y[:, 0], "team1": y[:, 0] / np.clip(f[f"allow_{stat}"].to_numpy(float), 0.7, 1.4),
               "team05": y[:, 0] / np.sqrt(np.clip(f[f"allow_{stat}"].to_numpy(float), 0.7, 1.4))}
        for k in ("p300", "p1500", "pr300", "pr1500"):
            adj[k] = y[:, 0] / rp[k][stat]
        keys = list(adj)
        S = E.ew_pre(f, np.column_stack([adj[k] for k in keys]), E.DEC_NEW)
        series_new = {k: S[:, i, :] for i, k in enumerate(keys)}; series_new["min"] = smin
        series_old = {k: v[:, 3:] for k, v in series_new.items()}
        for s in seasons:
            tr = ((f.season >= 2017) & (f.season < s)).to_numpy(); ev = ((f.season == s).to_numpy()) & keep
            for name, (hist, ctx, rk, dec) in names.items():
                path = C.OUT / f"perf_{stage}_{stat}_{name}_{s}.npz"
                if path.exists():
                    continue
                t = time.time()
                ser = series_new if dec == "new" else series_old
                decs = E.DEC_NEW if dec == "new" else E.DEC_OLD
                rate, phi, dk = E.fit_variant(f, stat, tr, ev, hist, ctx, decs, ser, rpos_ctx=rp[rk] if rk else None)
                idx, crps, logs = E.score_rows(f, stat, ev, rate, phi)
                np.savez(path, idx=idx, crps=crps, logs=logs, dk=np.array(dk), game=f.game_id.to_numpy()[idx], athlete=f.athlete_id.to_numpy()[idx], date=f.tip.astype(str).to_numpy()[idx],
                         rate=rate[idx].astype(np.float32), phi=phi[idx].astype(np.float32), mins=f['min'].to_numpy(float)[idx].astype(np.float32), y=f[stat].to_numpy(float)[idx])
                print(stage, stat, name, s, round(crps.mean(), 5), dk, round(time.time() - t), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
