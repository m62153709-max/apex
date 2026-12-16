"""Simulator joint vs Gaussian copula vs independence on the saved joint-exceedance pairs (E31 pair types), NFL-E51.
uv run python -m labs.football.phase4.player.dep_sim"""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtri

from apex import experiment, metrics as Mx
from labs.football.phase3.workload.common import OUT as OUT3
from labs.football.phase4.player import common4 as C
from labs.football.phase4.player import depcore as D
from labs.football.phase4.player.dependence import boot

warnings.filterwarnings("ignore")
TAGS = {"rec_recyds": ("y_rec", "y_rec_yds"), "car_rushyds": ("y_carries", "y_rush_yds"), "qb_rec": ("y_pass_yds", "y_rec_yds")}
FLOOR = 0.003


def cells_gc(p1, p2, rho):
    a1, a2 = ndtri(np.clip(1 - p1, 1e-4, 1 - 1e-4)), ndtri(np.clip(1 - p2, 1e-4, 1 - 1e-4))
    p11 = p1 + p2 - 1 + D.bvn_cdf(a1, a2, rho)
    return norm4(p11, p1, p2)


def norm4(p11, p1, p2):
    P = np.column_stack([p11, p1 - p11, p2 - p11, 1 - p1 - p2 + p11])
    P = np.clip(P, FLOOR, None)
    return P / P.sum(1, keepdims=True)


def ls(P, cell):
    return -np.log(P[np.arange(len(cell)), cell])


def main():
    R = C.load()[["event_id", "season", "date", "game_id", "played"] + [f"y_{s}" for s in C.STATS]].set_index("event_id")
    fr = []
    for tag, ss in (("sf0", [2020, 2021]), ("final", [2022, 2023, 2024, 2025, 2026])):
        for s in ss:
            p = pd.read_parquet(OUT3 / f"pairs_{tag}_{s}.parquet")
            p["season"] = s
            fr.append(p)
    P = pd.concat(fr, ignore_index=True)
    out = []
    for t, (c1, c2) in TAGS.items():
        d = P[P.tag == t].copy()
        keep = (R.played.reindex(d.ev1).to_numpy() == 1) & (R.played.reindex(d.ev2).to_numpy() == 1)
        d = d[keep].copy()
        r1, r2 = R.loc[d.ev1], R.loc[d.ev2]
        d["a"] = (r1[c1].to_numpy(float) > d.m1.to_numpy())
        d["b"] = (r2[c2].to_numpy(float) > d.m2.to_numpy())
        d["cell"] = np.where(d.a & d.b, 0, np.where(d.a & ~d.b, 1, np.where(~d.a & d.b, 2, 3)))
        d["date"] = r1.date.astype(str).to_numpy(); d["game_id"] = r1.game_id.to_numpy()
        d["tag"] = t
        out.append(d)
    A = pd.concat(out, ignore_index=True)
    res = {}
    rows = []
    for t, d in A.groupby("tag"):
        d = d.copy()
        for k in ("ls_ind", "ls_sim", "ls_gc", "p_gc"):
            d[k] = np.nan
        par = {}
        for s in (2022, 2023, 2024, 2025, 2026):
            tr = d[d.season < s]
            best, br = -1e18, 0.0
            for rho in D.RHOS[::2]:
                ll = -ls(cells_gc(tr.p1.to_numpy(), tr.p2.to_numpy(), rho), tr.cell.to_numpy()).sum()
                if ll > best:
                    best, br = ll, rho
            par[s] = float(br)
            te = d.season == s
            sub = d[te]
            p1, p2, pj = sub.p1.to_numpy(), sub.p2.to_numpy(), sub.pj.to_numpy()
            d.loc[te, "ls_ind"] = ls(norm4(p1 * p2, p1, p2), sub.cell.to_numpy())
            d.loc[te, "ls_sim"] = ls(norm4(pj, p1, p2), sub.cell.to_numpy())
            Pg = cells_gc(p1, p2, br)
            d.loc[te, "ls_gc"] = ls(Pg, sub.cell.to_numpy())
            d.loc[te, "p_gc"] = Pg[:, 0]
        tt = d[d.season >= 2022]
        r = {"n": len(tt), "rho": par, "ls_ind": float(tt.ls_ind.mean()), "ls_sim": float(tt.ls_sim.mean()), "ls_gc": float(tt.ls_gc.mean()),
             "sim_ind": boot((tt.ls_sim - tt.ls_ind).to_numpy(), tt), "gc_ind": boot((tt.ls_gc - tt.ls_ind).to_numpy(), tt), "sim_gc": boot((tt.ls_sim - tt.ls_gc).to_numpy(), tt)}
        res[t] = r
        rows.append(tt)
        print(t, r["n"], {k: round(r[k]["mean"], 4) for k in ("sim_ind", "gc_ind", "sim_gc")}, r["sim_gc"]["ci95"], flush=True)
    T = pd.concat(rows, ignore_index=True)
    tt = T
    res["all"] = {"n": len(tt), "sim_ind": boot((tt.ls_sim - tt.ls_ind).to_numpy(), tt), "gc_ind": boot((tt.ls_gc - tt.ls_ind).to_numpy(), tt), "sim_gc": boot((tt.ls_sim - tt.ls_gc).to_numpy(), tt)}
    json.dump(res, open(C.OUT / "dep_sim_results.json", "w"), indent=1, default=float)
    # binary both-above logloss (E31 metric) for an experiment record
    T["y"] = (T.cell == 0).astype(float)
    T["p_ind"] = (T.p1 * T.p2).clip(1e-3, 1 - 1e-3)
    T["p_sim"] = T.pj.clip(1e-3, 1 - 1e-3)
    T["p_gc"] = T.p_gc.clip(1e-3, 1 - 1e-3)
    ll = lambda p: -(T.y * np.log(p) + (1 - T.y) * np.log(1 - p))
    bin_res = {"sim_ind": boot((ll(T.p_sim) - ll(T.p_ind)).to_numpy(), T), "gc_ind": boot((ll(T.p_gc) - ll(T.p_ind)).to_numpy(), T), "sim_gc": boot((ll(T.p_sim) - ll(T.p_gc)).to_numpy(), T)}
    res["binary_both_above"] = bin_res
    json.dump(res, open(C.OUT / "dep_sim_results.json", "w"), indent=1, default=float)
    print("binary", {k: (round(v["mean"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in bin_res.items()})
    T[["tag", "ev1", "ev2", "season", "date", "game_id", "y", "p_ind", "p_sim", "p_gc"]].to_parquet(C.OUT / "dep_sim_test.parquet")


if __name__ == "__main__":
    main()
