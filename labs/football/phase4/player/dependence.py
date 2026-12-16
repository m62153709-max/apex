"""Within-game dependence done against copula / mixture baselines (NFL-E51, E52); pre-registered in nfl_player_phase4_prereg.md.
uv run python -m apex.resources run --name nfl_p4_dep -- uv run python -m labs.football.phase4.player.dependence
"""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtri

from apex import metrics as Mx
from labs.football.phase3.workload.common import OUT as OUT3
from labs.football.phase4.player import common4 as C
from labs.football.phase4.player import depcore as D

warnings.filterwarnings("ignore")
VALS, TESTS = [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025, 2026]
SAME = [("rec", "rec_yds"), ("targets", "rec"), ("targets", "rec_yds"), ("carries", "rush_yds"), ("pass_att", "pass_yds")]
CROSS = ["qb_recyds", "qb_att_rb_car", "wr1_wr2_recyds"]
COLS = ["event_id", "game_id", "team", "pos", "pid", "season", "date", "played", "tgt_share_h4", "car_share_h4"] + [f"y_{s}" for s in C.STATS]


def load():
    R = C.load()[COLS]
    R = R[R.played == 1].set_index("event_id")
    S = {}
    fr = []
    for tag, ss in (("sf0", VALS), ("final", TESTS)):
        for s in ss:
            fr.append(pd.read_parquet(OUT3 / f"sim_{tag}_{s}.parquet", columns=["event_id", "stat", "q39"]))
    F = pd.concat(fr, ignore_index=True)
    for st, d in F.groupby("stat"):
        d = d[d.event_id.isin(R.index)].drop_duplicates("event_id").set_index("event_id")
        S[st] = pd.DataFrame({"q": list(np.stack(d.q39.to_numpy()).astype(float))}, index=d.index)
    return R, S


def pairs(R, S):
    out = []
    for sx, sy in SAME:
        ev = S[sx].index.intersection(S[sy].index)
        r = R.loc[ev]
        out.append(pd.DataFrame({"ptype": f"{sx}|{sy}", "ev1": ev, "ev2": ev, "game_id": r.game_id.to_numpy(), "date": r.date.astype(str).to_numpy(),
                                 "season": r.season.to_numpy(), "sx": sx, "sy": sy, "x": r[f"y_{sx}"].to_numpy(float), "y": r[f"y_{sy}"].to_numpy(float),
                                 "q1": list(np.stack(S[sx].loc[ev].q.to_numpy())), "q2": list(np.stack(S[sy].loc[ev].q.to_numpy()))}))
    # cross-player, same team-game
    def top(stat, sel, key):
        ev = S[stat].index
        r = R.loc[ev][sel(R.loc[ev])]
        r = r.reset_index().sort_values(["game_id", "team", key], ascending=[True, True, False])
        return r
    qb_pass = R.loc[S["pass_yds"].index].reset_index()[["event_id", "game_id", "team"]].rename(columns={"event_id": "e_qb"})
    rec = top("rec_yds", lambda d: d.pos != "QB", "tgt_share_h4")
    r1 = rec.groupby(["game_id", "team"]).head(1)[["game_id", "team", "event_id"]].rename(columns={"event_id": "e_r1"})
    wr = rec[rec.pos == "WR"].groupby(["game_id", "team"]).head(2)
    w1 = wr.groupby(["game_id", "team"]).nth(0).reset_index()[["game_id", "team", "event_id"]].rename(columns={"event_id": "e_w1"}) if False else None
    wr["rk"] = wr.groupby(["game_id", "team"]).cumcount()
    w = wr.pivot(index=["game_id", "team"], columns="rk", values="event_id").dropna().reset_index()
    w.columns = ["game_id", "team", "e_w1", "e_w2"]
    rb = top("carries", lambda d: d.pos == "RB", "car_share_h4").groupby(["game_id", "team"]).head(1)[["game_id", "team", "event_id"]].rename(columns={"event_id": "e_rb"})

    def mk(name, d, e1, e2, sx, sy, s1, s2):
        d = d.dropna(subset=[e1, e2])
        r1_, r2_ = R.loc[d[e1]], R.loc[d[e2]]
        return pd.DataFrame({"ptype": name, "ev1": d[e1].to_numpy(), "ev2": d[e2].to_numpy(), "game_id": r1_.game_id.to_numpy(), "date": r1_.date.astype(str).to_numpy(),
                             "season": r1_.season.to_numpy(), "sx": sx, "sy": sy, "x": r1_[f"y_{sx}"].to_numpy(float), "y": r2_[f"y_{sy}"].to_numpy(float),
                             "q1": list(np.stack(S[sx].loc[d[e1]].q.to_numpy())), "q2": list(np.stack(S[sy].loc[d[e2]].q.to_numpy()))})
    out.append(mk("qb_recyds", qb_pass.merge(r1, on=["game_id", "team"]).rename(columns={"e_qb": "a", "e_r1": "b"}), "a", "b", "pass_yds", "rec_yds", 0, 0))
    out.append(mk("qb_att_rb_car", qb_pass.merge(rb, on=["game_id", "team"]).rename(columns={"e_qb": "a", "e_rb": "b"}), "a", "b", "pass_yds", "carries", 0, 0))
    out[-1]["sx"] = "pass_att"
    # attempts need the attempts quantiles, not yards: rebuild for that type
    d = qb_pass.merge(rb, on=["game_id", "team"])
    d = d[d.e_qb.isin(S["pass_att"].index)]
    r1_, r2_ = R.loc[d.e_qb], R.loc[d.e_rb]
    out[-1] = pd.DataFrame({"ptype": "qb_att_rb_car", "ev1": d.e_qb.to_numpy(), "ev2": d.e_rb.to_numpy(), "game_id": r1_.game_id.to_numpy(), "date": r1_.date.astype(str).to_numpy(),
                            "season": r1_.season.to_numpy(), "sx": "pass_att", "sy": "carries", "x": r1_["y_pass_att"].to_numpy(float), "y": r2_["y_carries"].to_numpy(float),
                            "q1": list(np.stack(S["pass_att"].loc[d.e_qb].q.to_numpy())), "q2": list(np.stack(S["carries"].loc[d.e_rb].q.to_numpy()))})
    out.append(mk("wr1_wr2_recyds", w, "e_w1", "e_w2", "rec_yds", "rec_yds", 0, 0))
    P = pd.concat(out, ignore_index=True)
    return P


def boot(d, P):
    a = Mx.paired_bootstrap(d, P.date.to_numpy())
    b = Mx.paired_bootstrap(d, P.game_id.to_numpy())
    return {"mean": a["mean"], "ci95": [min(a["ci95"][0], b["ci95"][0]), max(a["ci95"][1], b["ci95"][1])], "p": max(a["p"], b["p"]), "n": a["n"]}


def run_cells(P, seed=7):
    rng = np.random.default_rng(seed)
    q1, q2 = np.stack(P.q1.to_numpy()), np.stack(P.q2.to_numpy())
    u = D.pit(P.x.to_numpy(float), q1, rng)
    v = D.pit(P.y.to_numpy(float), q2, rng)
    P["u"], P["v"] = u, v
    P["cell"] = D.cell_of(u, v)
    return P


def main():
    R, S = load()
    P = pairs(R, S)
    P = run_cells(P)
    print(P.groupby("ptype").size().to_dict(), flush=True)
    res = {"pairs": {}, "n_pairs": int(len(P))}
    rows = []
    rng = np.random.default_rng(11)
    for pt, d in P.groupby("ptype"):
        par = {}
        d = d.copy()
        d["ls_ind"] = np.nan; d["ls_gc"] = np.nan; d["ls_mix"] = np.nan; d["es_ind"] = np.nan; d["es_gc"] = np.nan; d["es_mix"] = np.nan
        for s in TESTS:
            tr = d[d.season.isin(range(2018, s))]
            te = d.season == s
            rho = D.fit_gc(tr.cell.to_numpy())
            mix = D.fit_mix(tr.cell.to_numpy())
            par[s] = {"rho": rho, "mix": mix, "n_train": int(len(tr))}
            c = d.loc[te, "cell"].to_numpy()
            d.loc[te, "ls_ind"] = D.cell_logscore(c, "ind", None)
            d.loc[te, "ls_gc"] = D.cell_logscore(c, "gc", rho)
            d.loc[te, "ls_mix"] = D.cell_logscore(c, "mix", mix)
            sx, sy = float(tr.x.std()) + 1e-9, float(tr.y.std()) + 1e-9
            sub = d[te]
            qx, qy = np.stack(sub.q1.to_numpy()), np.stack(sub.q2.to_numpy())
            x, y = sub.x.to_numpy(float), sub.y.to_numpy(float)
            for nm, kind, pr in (("ind", "ind", None), ("gc", "gc", rho), ("mix", "mix", mix)):
                d.loc[te, "es_" + nm] = D.energy(qx, qy, x, y, sx, sy, kind, pr, np.random.default_rng(100 + s))
        t = d[d.season.isin(TESTS)]
        r = {"n": int(len(t)), "params": par,
             "ls_ind": float(t.ls_ind.mean()), "ls_gc": float(t.ls_gc.mean()), "ls_mix": float(t.ls_mix.mean()),
             "es_ind": float(t.es_ind.mean()), "es_gc": float(t.es_gc.mean()), "es_mix": float(t.es_mix.mean()),
             "gc_ind_ls": boot((t.ls_gc - t.ls_ind).to_numpy(), t), "mix_gc_ls": boot((t.ls_mix - t.ls_gc).to_numpy(), t),
             "mix_ind_ls": boot((t.ls_mix - t.ls_ind).to_numpy(), t),
             "gc_ind_es": boot((t.es_gc - t.es_ind).to_numpy(), t), "mix_gc_es": boot((t.es_mix - t.es_gc).to_numpy(), t),
             "pearson_pit": float(np.corrcoef(ndtri(t.u), ndtri(t.v))[0, 1])}
        res["pairs"][pt] = r
        rows.append(t.assign(ptype=pt))
        print(pt, r["n"], round(r["gc_ind_ls"]["mean"], 4), r["gc_ind_ls"]["ci95"], round(r["mix_gc_ls"]["mean"], 4), round(r["gc_ind_es"]["mean"], 4), flush=True)
    # Holm over pair types on the primary (GC - ind, log score)
    ps = {k: v["gc_ind_ls"]["p"] for k, v in res["pairs"].items()}
    order = sorted(ps, key=ps.get)
    m, run_max = len(order), 0.0
    for i, k in enumerate(order):
        run_max = max(run_max, min(1.0, (m - i) * ps[k]))
        res["pairs"][k]["holm_gc_ind"] = run_max
    T = pd.concat(rows, ignore_index=True)
    T[["ptype", "ev1", "ev2", "game_id", "date", "season", "x", "y", "u", "v", "cell", "ls_ind", "ls_gc", "ls_mix", "es_ind", "es_gc", "es_mix"]].to_parquet(C.OUT / "dep_test_cells.parquet")
    json.dump(res, open(C.OUT / "dep_l0_results.json", "w"), indent=1, default=float)
    # PIT cells for training seasons too (used by L1 comparison of fitted rho stability)
    P[P.season.isin(VALS)][["ptype", "season", "cell"]].to_parquet(C.OUT / "dep_val_cells.parquet")


if __name__ == "__main__":
    main()
