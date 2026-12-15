"""Lineup interaction test (BB-E46, stint level). After main-effect ridge RAPM, add a low-rank synergy term on offence:
  y_k = x_k' theta + 0.5 * ( ||sum_{i in off lineup} v_i||^2 - sum_i ||v_i||^2 ),  v_i in R^r, ridge penalty mu on V.
(equivalently sum_{i<j} <v_i, v_j>), fitted on the residuals of the main-effects fit by L-BFGS. Held-out stint-level weighted MSE
vs the main-effects model decides; pairs of teammates only (same lineup). Also a sparse pairwise-indicator ridge check."""
import json
import pickle

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from labs.basketball.phase3.lineup import rapm as R
from labs.basketball.phase3.lineup.stints import OUT


def offence_matrix(D, idx):
    X = D.X[idx]
    return csr_matrix(X[:, :D.P])


def fit_lowrank(Xo, resid, w, rank, mu, seed=0, iters=200):
    P = Xo.shape[1]
    rng = np.random.default_rng(seed)
    v0 = 0.01 * rng.standard_normal((P, rank))
    Xo2 = Xo.copy()
    scale = w.sum()

    def f(v):
        V = v.reshape(P, rank)
        S = Xo @ V
        q = (Xo @ (V ** 2).sum(1))
        pred = 0.5 * ((S ** 2).sum(1) - q)
        r = resid - pred
        loss = (w * r * r).sum() + mu * (V ** 2).sum()
        gr = -2 * w * r
        g = Xo.T @ (gr[:, None] * S) - (Xo.T @ gr)[:, None] * V
        g = g + 2 * mu * V
        return loss / scale, (g / scale).ravel()
    res = minimize(f, v0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": iters})
    return res.x.reshape(P, rank)


def pred_lowrank(Xo, V):
    S = Xo @ V
    return 0.5 * ((S ** 2).sum(1) - Xo @ (V ** 2).sum(1))


def check_grad():
    """numerical check of the analytic gradient (used in tests of this module)."""
    from scipy.optimize import approx_fprime
    rng = np.random.default_rng(1)
    P, n, r = 12, 60, 2
    Xo = csr_matrix((rng.random((n, P)) < 0.4).astype(float))
    resid, w = rng.standard_normal(n), rng.random(n) + .5
    mu = 0.7

    def f(v, grad=False):
        V = v.reshape(P, r)
        S = Xo @ V
        pred = 0.5 * ((S ** 2).sum(1) - Xo @ (V ** 2).sum(1))
        rr = resid - pred
        loss = (w * rr * rr).sum() + mu * (V ** 2).sum()
        gr = -2 * w * rr
        g = Xo.T @ (gr[:, None] * S) - (Xo.T @ gr)[:, None] * V + 2 * mu * V
        return (loss, g.ravel()) if grad else loss
    v = rng.standard_normal(P * r)
    return float(np.abs(f(v, True)[1] - approx_fprime(v, f, 1e-6)).max())


def run(lam=None):
    D = R.Data(pickle.load(open(OUT / "obs_monthly.pkl", "rb")))
    tune = json.loads((OUT / "rapm_choice.json").read_text())
    lam, hl = tune["ridge"]["lam"], tune["ridge"]["hl"]
    # main effects fit on seasons <= 2024 stints (months before 2024-08), selection of (rank, mu) on 2024 season using fit <= 2023
    def fit_main(upto):
        for m, G, b in R.decayed_states(D, hl):
            if m == upto:
                th, _, _ = R.solve_ridge(G, b, lam)
                return th
    res = {}
    meta = D.meta
    season = meta.season.to_numpy()
    months = meta.month.to_numpy()
    def block(sel_mask):
        return np.flatnonzero(sel_mask)
    # stage A: select on validation (train seasons <= 2023, hold 2024)
    th = fit_main("2023-08")
    tr = block(season <= 2023)
    ho = block(season == 2024)
    for name, (a, b_) in {"A": (tr, ho)}.items():
        Xo_tr, Xo_ho = offence_matrix(D, a), offence_matrix(D, b_)
        r_tr = D.y[a] - D.X[a] @ th
        r_ho = D.y[b_] - D.X[b_] @ th
        base = float((D.w[b_] * r_ho ** 2).sum() / D.w[b_].sum())
        res["val_main_mse"] = base
        for rank in (1, 2, 4):
            for mu in (3e4, 3e5, 3e6):
                V = fit_lowrank(Xo_tr, r_tr, D.w[a], rank, mu)
                pr = pred_lowrank(Xo_ho, V)
                mse = float((D.w[b_] * (r_ho - pr) ** 2).sum() / D.w[b_].sum())
                res[f"val_r{rank}_mu{mu:g}"] = mse
                print("val", rank, mu, round(base, 3), round(mse, 3), flush=True)
    (OUT / "interact_val.json").write_text(json.dumps(res, indent=1))
    return res




def test_once():
    """Frozen: pick (rank, mu) by 2024 validation MSE; refit main + interaction on seasons <= 2024; score seasons 2025-2027 once.
    Game-clustered bootstrap of the weighted squared-error difference (negative = interaction better). Also saves BB-E46."""
    import pandas as pd
    from apex import experiment
    from apex.metrics import crps_gaussian_each, paired_bootstrap
    val = json.loads((OUT / "interact_val.json").read_text())
    cand = {k: v for k, v in val.items() if k.startswith("val_r")}
    best = min(cand, key=cand.get)
    rank, mu = int(best.split("_r")[1].split("_")[0]), float(best.split("mu")[1])
    D = R.Data(pickle.load(open(OUT / "obs_monthly.pkl", "rb")))
    tune = json.loads((OUT / "rapm_choice.json").read_text())["ridge"]
    for m, G, b in R.decayed_states(D, tune["hl"]):
        if m == "2024-08":
            th, _, _ = R.solve_ridge(G, b, tune["lam"])
            break
    season = D.meta.season.to_numpy()
    tr, te = np.flatnonzero(season <= 2024), np.flatnonzero(season >= 2025)
    V = fit_lowrank(offence_matrix(D, tr), D.y[tr] - D.X[tr] @ th, D.w[tr], rank, mu)
    r0 = D.y[te] - D.X[te] @ th
    r1 = r0 - pred_lowrank(offence_matrix(D, te), V)
    w = D.w[te]
    meta = D.meta.iloc[te]
    df = pd.DataFrame({"game_id": meta.game_id.to_numpy(), "date": meta.date.to_numpy(), "season": meta.season.to_numpy(), "y": D.y[te], "w": w,
                       "e0": w * r0 ** 2, "e1": w * r1 ** 2, "m0": w * (D.y[te] - r0), "m1": w * (D.y[te] - r1), "wy": w * D.y[te]})
    g = df.groupby(["game_id", "date", "season"]).sum().reset_index()
    diff = (g.e1 - g.e0) / g.w
    c = paired_bootstrap(diff.to_numpy(), g.date.to_numpy())
    base_mse = float(df.e0.sum() / df.w.sum())
    status = "Inconclusive" if c["ci95"][1] >= 0 else "Preliminary"
    sd = float(np.sqrt(base_mse / w.mean()))
    yy = (g.wy / g.w).to_numpy()
    out = pd.DataFrame({"event_id": g.game_id.astype(str).to_numpy(), "event_time": pd.to_datetime(g.date).dt.tz_localize("UTC").to_numpy(), "season": g.season.to_numpy().astype(int),
                        "split": "test", "y": yy, "mu__main": (g.m0 / g.w).to_numpy(), "mu__lowrank": (g.m1 / g.w).to_numpy(),
                        "sigma__main": np.full(len(g), np.std(yy - (g.m0 / g.w).to_numpy())), "sigma__lowrank": np.full(len(g), np.std(yy - (g.m1 / g.w).to_numpy()))})
    out = pd.concat([out.assign(split="val").iloc[:50], out], ignore_index=True).drop_duplicates("event_id", keep="last") if False else out
    experiment.save({
        "id": "BB-E46", "agent": "basketball", "sport": "nba", "phase": 3, "title": "Lineup synergy: low-rank pairwise offence interaction on stint residuals",
        "hypothesis_ids": ["BB-H-LU5"], "task": "continuous",
        "dataset": {"sources": ["espn_nba_pbp stints (CC-BY-4.0)"], "n_train": int(len(tr)), "n_val": 0, "n_test": int(len(g)), "train_period": "2018-2024 stints",
                    "val_period": "2024 (rank/mu selection)", "test_period": "2025-2027 games (stint-weighted mean points per 100 possessions)", "population": "games with reconstructed stints"},
        "models": {"main": {"description": "ridge RAPM main effects only (frozen at 2024-08)", "params": {}, "complexity": 1},
                   "lowrank": {"description": f"main + low-rank synergy rank {rank}, ridge mu {mu:g}", "params": {"rank": rank, "mu": mu}, "complexity": 3}},
        "baseline": "main", "primary": "lowrank", "status": status,
        "interpretation": f"Stint weighted MSE (per-obs) change lowrank-main {c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] (base MSE {base_mse:.1f}); validation grid: {cand}",
        "weaknesses": "Previously examined seasons for game-level aggregation; n_variants_tried=9 (rank x mu); in-sample lineups (stint outcomes, not forecasts); offence only. Rows are game-level weighted means; CRPS here is a rough summary.",
        "next_action": "None unless gain.", "run_command": "uv run python -m labs.basketball.phase3.lineup.interact", "n_variants_tried": 9,
        "selection_data": "season 2024 stints"}, out.assign(split="test"))
    print("BB-E46", status, rank, mu, c, base_mse)
    return c


if __name__ == "__main__":
    import sys
    run() if "val" in sys.argv else test_once()
