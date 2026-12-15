"""MATH-E25: simulation recovery of the dynamic-strength framework (NBA-like world).

uv run python -m labs.mathematics.phase3.exp_sim
Generator: 30 teams, 1230 games/season, 6 seasons; rating random walk q per game (truth q=0.10 dynamic world, q=0 static
world), offseason h <- rho h + N(0,tau) (rho=0.63, tau=6.9), r=145, hfa=2.8. Fit on seasons 1-4 (type-II ML), score seasons
5-6 (CRPS). 10 replicates per world. Compares kf_dyn / kf_seasonal / tuned Elo; reports recovery of q.
"""
import numpy as np
import pandas as pd

from apex import metrics as M
from labs.mathematics.phase3 import common3 as C
from labs.mathematics.phase3.lib import statespace as ss

N, SEAS, GPS = 30, 6, 1230
TRUE = dict(rho=0.63, tau=6.9, r=145.0, hfa=2.8)


def simulate(q, rng):
    h = rng.normal(0, 4, N)
    a_, b_, y_, s_ = [], [], [], []
    for s in range(SEAS):
        h = TRUE["rho"] * h + rng.normal(0, np.sqrt(TRUE["tau"]), N) if s else h
        for g in range(GPS):
            a, b = rng.choice(N, 2, replace=False)
            h[a] += rng.normal(0, np.sqrt(q)); h[b] += rng.normal(0, np.sqrt(q))
            a_.append(a); b_.append(b); s_.append(s)
            y_.append(h[a] - h[b] + TRUE["hfa"] + rng.normal(0, np.sqrt(TRUE["r"])))
    return np.array(a_), np.array(b_), np.array(y_), np.array(s_)


def main():
    out, rows = [], []
    for world, q in (("dynamic", 0.10), ("static", 0.0)):
        for rep in range(10):
            rng = np.random.default_rng(1000 + rep + (0 if q else 500))
            a, b, y, s = simulate(q, rng)
            home, est = np.ones(len(y)), s <= 3
            st = dict(q=0.05, r=150.0, hfa=2.0, rho=0.7, tau=5.0, p0=16.0)
            dyn = ss.fit_filter(a, b, y, home, s, N, est_mask=est, start=st, maxiter=250)[0]
            sea = ss.fit_filter(a, b, y, home, s, N, est_mask=est, free=("r", "hfa", "rho", "tau", "p0"),
                                start={**st, "q": 0.0}, maxiter=250)[0]
            elo = ss.fit_elo(a, b, y, home, s, N, est_mask=est, maxiter=200)[0]
            te = s >= 4
            md, vd = ss.run_gaussian(a, b, y, home, s, N, dyn)
            ms, vs = ss.run_gaussian(a, b, y, home, s, N, sea)
            me = ss.run_elo(a, b, y, home, s, N, elo["K"], elo["rho"], elo["hfa"], elo["c"])
            L = {"kf_dyn": M.crps_gaussian_each(y[te], md[te], np.sqrt(vd[te])),
                 "kf_seasonal": M.crps_gaussian_each(y[te], ms[te], np.sqrt(vs[te])),
                 "elo": M.crps_gaussian_each(y[te], me[te], np.full(te.sum(), elo["s"]))}
            out.append({"world": world, "rep": rep, "q_hat": dyn.q, "tau_hat": dyn.tau, "rho_hat": dyn.rho, "r_hat": dyn.r,
                        **{f"crps_{k}": float(v.mean()) for k, v in L.items()}})
            if world == "dynamic":
                t0 = np.where(te)[0]
                rows.append(pd.DataFrame({"event_id": [f"{rep}_{i}" for i in t0], "event_time": pd.Timestamp("2030-01-01", tz="UTC") + pd.to_timedelta(t0 // 8 + rep * 1000, unit="D"),
                                          "season": 2030 + s[te], "split": "test", "y": y[te],
                                          "mu__kf_dyn": md[te], "sigma__kf_dyn": np.sqrt(vd[te]), "mu__elo": me[te],
                                          "sigma__elo": elo["s"], "mu__kf_seasonal": ms[te], "sigma__kf_seasonal": np.sqrt(vs[te])}))
            print(world, rep, out[-1], flush=True)
    df = pd.DataFrame(out)
    summ = {w: {"q_true": q, "q_hat_mean": float(g.q_hat.mean()), "q_hat_sd": float(g.q_hat.std()),
                "q_hat_median": float(g.q_hat.median()),
                **{c: float(g[c].mean()) for c in g if c.startswith("crps_")},
                "dyn_minus_elo": float((g.crps_kf_dyn - g.crps_elo).mean()),
                "dyn_minus_elo_se": float((g.crps_kf_dyn - g.crps_elo).std() / np.sqrt(len(g))),
                "tau_hat_mean": float(g.tau_hat.mean()), "rho_hat_mean": float(g.rho_hat.mean()), "r_hat_mean": float(g.r_hat.mean())}
            for (w, q), g in zip((("dynamic", 0.10), ("static", 0.0)), [df[df.world == "dynamic"], df[df.world == "static"]])}
    C.jdump({"truth": TRUE, "replicates": out, "summary": summ}, C.RES / "MATH-E25_summary.json")
    f = pd.concat(rows, ignore_index=True)
    d = f[f.split == "test"]
    cmp = C.compare(M.crps_gaussian_each(d.y.to_numpy(), d["mu__kf_dyn"].to_numpy(), d["sigma__kf_dyn"].to_numpy()),
                    M.crps_gaussian_each(d.y.to_numpy(), d["mu__elo"].to_numpy(), d["sigma__elo"].to_numpy()), C.day_of(d.event_time), 0.02)
    meta = {"id": "MATH-E25", "sport": "simulation", "title": "Simulation recovery: dynamic-strength state-space filter vs Elo (NBA-like world)",
            "hypothesis_ids": ["MATH-H11"], "task": "continuous",
            "dataset": {"sources": ["synthetic, labs.mathematics.phase3.exp_sim"], "n_train": 0, "n_val": 0, "n_test": len(d),
                        "train_period": "simulated seasons 1-4", "val_period": "none", "test_period": "simulated seasons 5-6"},
            "models": {"kf_dyn": {"description": "ML-estimated dynamic filter", "params": {}, "complexity": "medium"},
                       "kf_seasonal": {"description": "q=0 filter", "params": {}, "complexity": "low"},
                       "elo": {"description": "tuned Elo", "params": {}, "complexity": "low"}},
            "baseline": "elo", "primary": "kf_dyn", "status": cmp["status"], "n_variants_tried": 3, "selection_data": "simulated training seasons",
            "min_effect": 0.02,
            "interpretation": f"Dynamic world (q=0.10): q_hat mean {summ['dynamic']['q_hat_mean']:.3f} (sd {summ['dynamic']['q_hat_sd']:.3f}); kf_dyn minus elo CRPS {cmp['mean']:+.4f} [{cmp['ci95'][0]:+.4f},{cmp['ci95'][1]:+.4f}]. Static world q_hat mean {summ['static']['q_hat_mean']:.3f}. Simulation: no real-data claim.",
            "weaknesses": "10 replicates per world; one parameter set; simulated games are exchangeable pairs (no schedule structure); day clusters synthetic.",
            "next_action": "none", "run_command": "uv run python -m labs.mathematics.phase3.exp_sim"}
    C.save_experiment(meta, f)
    print(summ)


main()
