"""LIT-019: Brill, Deshpande & Wyner time-through-the-order penalty (MAP + Laplace instead of Stan).
run: OMP_NUM_THREADS=2 uv run python -m labs.replication.b.ttop
"""
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from apex import RAW, SEED
from labs.replication.b.common import boot_diff, dump, save

SRC = ["Retrosheet season CSVs 2011-2025 (see Retrosheet notice in data/manifests/mlb.jsonl)"]
W = np.array([0, .690, .719, .870, 1.217, 1.529, 1.940])  # 2019 weights: out uBB HBP 1B 2B 3B HR
NU2, TAU2 = .05 ** 2, .5 ** 2


def plays(y):
    z = zipfile.ZipFile(RAW / "mlb" / "retrosheet" / f"{y}csvs.zip")
    cols = ["gid", "batteam", "pitteam", "vis_home", "batter", "pitcher", "bathand", "pithand", "pa", "single",
            "double", "triple", "hr", "hbp", "walk", "iw", "date", "gametype"]
    d = pd.read_csv(z.open(f"{y}plays.csv"), usecols=cols, low_memory=False)
    d = d[(d.gametype == "regular") & (d.pa == 1)].copy()
    d["order"] = np.arange(len(d))
    d["k"] = np.select([d.hr == 1, d.triple == 1, d.double == 1, d.single == 1, d.hbp == 1, d.walk == 1],
                       [6, 5, 4, 3, 2, 1], 0)
    d["woba"] = W[d.k]
    bats = pd.read_csv(z.open(f"{y}allplayers.csv")).drop_duplicates("id").set_index("id").bat
    d["switch"] = d.batter.map(bats).eq("B")
    return d


def season_frame(y):
    prev, d = plays(y - 1), plays(y)
    starter = d.sort_values("order").groupby(["gid", "pitteam"]).pitcher.transform("first")
    d["is_sp"] = d.pitcher == starter
    d["t"] = d.groupby(["gid", "pitcher"]).cumcount() + 1
    d = d.sort_values(["date", "gid", "order"])
    for role in ("batter", "pitcher"):
        base = prev[prev.iw != 1].groupby(role).woba.mean()
        prior = d[role].map(base).fillna(base.median()).to_numpy()
        v = d.woba.where(d.iw != 1, 0.0)
        cnt = (d.iw != 1).astype(int)
        s = v.groupby(d[role]).cumsum() - v
        j = cnt.groupby(d[role]).cumsum() - cnt
        theta = (s.to_numpy() / TAU2 + prior / NU2) / (j.to_numpy() / TAU2 + 1 / NU2)
        theta = np.clip(theta, .02, .98)
        d["x_" + role] = np.log(theta / (1 - theta))
    d["hand"] = (d.bathand == d.pithand).astype(float)
    d["home"] = d.vis_home.astype(float)
    a = d[d.is_sp & (d.t <= 27) & (d.iw != 1) & ~d.switch].copy()
    faced = d[d.is_sp].groupby(["gid", "pitcher"]).t.max()
    a["reached3"] = faced.reindex(pd.MultiIndex.from_frame(a[["gid", "pitcher"]])).to_numpy() >= 19
    a["season"] = y
    return a[["gid", "pitcher", "batter", "date", "order", "season", "k", "woba", "t", "x_batter", "x_pitcher",
              "hand", "home", "reached3"]]


def design(t, xb, xp, hand, home, kind):
    cols = [np.ones_like(t, float)]
    names = ["a0"]
    if kind in ("step", "continuous"):
        cols.append(t.astype(float))
        names.append("a1")
    if kind in ("step", "tto_only"):
        cols += [((t >= 10) & (t <= 18)).astype(float), (t >= 19).astype(float)]
        names += ["b2", "b3"]
    cols += [xb, xp, hand, home]
    names += ["eb", "ep", "eh", "em"]
    return np.column_stack(cols), names


def X_of(a, kind):
    return design(a.t.to_numpy(), a.x_batter.to_numpy(), a.x_pitcher.to_numpy(), a.hand.to_numpy(),
                  a.home.to_numpy(), kind)


def probs(B, X):
    eta = np.column_stack([np.zeros(len(X)), X @ B])
    eta -= eta.max(1, keepdims=True)
    p = np.exp(eta)
    return p / p.sum(1, keepdims=True)


def fit(a, kind, cov=False, bounded=True):
    X, names = X_of(a, kind)
    Y = np.eye(7)[a.k.to_numpy()][:, 1:]
    p, K = X.shape[1], 6
    slope = names.index("a1") if "a1" in names else None
    scale = np.ones(p)
    if slope is not None:
        scale[slope] = 10.0  # optimise on t/10 for conditioning
    Z = X / scale

    def obj(th):
        C = th.reshape(p, K)
        B = C / scale[:, None]
        P = probs(C, Z)
        nll = -np.sum(np.log(P[np.arange(len(a)), a.k.to_numpy()] + 1e-300))
        pen = .5 * B ** 2
        gp = B.copy()
        if slope is not None:  # half-t7 on the slope instead of N(0,1)
            pen[slope] = 4 * np.log1p(B[slope] ** 2 / 7)
            gp[slope] = 8 * B[slope] / (7 + B[slope] ** 2)
        g = Z.T @ (P[:, 1:] - Y) + gp / scale[:, None]
        return nll + pen.sum(), g.ravel()

    bounds = [(0, None) if (bounded and slope is not None and i == slope) else (None, None) for i in range(p) for _ in range(K)]
    x0 = np.zeros(p * K)
    x0[:K] = np.log(np.clip(Y.mean(0), 1e-4, 1) / (1 - Y.mean(0).sum()))
    r = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 5000, "ftol": 1e-11, "gtol": 1e-5, "maxcor": 50})
    B = r.x.reshape(p, K) / scale[:, None]
    if not cov:
        return B, names
    P = probs(B, X)[:, 1:]
    H = np.zeros((p * K, p * K))
    for i in range(K):
        for j in range(i, K):
            w = P[:, i] * ((i == j) - P[:, j])
            blk = X.T @ (X * w[:, None])
            H[i::K, j::K] = blk
            H[j::K, i::K] = blk.T
    H += np.eye(p * K)  # prior precision (approximation for the slope)
    return B, names, np.linalg.inv(H)


def xw(B, names, t, xb, xp, hand, home, t2=None, t3=None):
    X, _ = design(np.asarray(t), np.full(len(t), xb), np.full(len(t), xp), np.full(len(t), hand),
                  np.full(len(t), home), "step")
    if t2 is not None:
        X[:, names.index("b2")] = t2
        X[:, names.index("b3")] = t3
    return 1000 * probs(B, X) @ W


def analyse(a, train_year):
    f = a[a.reached3]
    B, names, V = fit(f, "step", cov=True)
    rng = np.random.default_rng(SEED)
    L = np.linalg.cholesky((V + V.T) / 2)
    draws = B.ravel() + rng.standard_normal((1000, B.size)) @ L.T
    logit = lambda v: np.log(v / (1 - v))
    q = {}
    for role, col in (("batter", "x_batter"), ("pitcher", "x_pitcher")):
        means = f[col].median()
        q[role] = means
    xb, xp = q["batter"], q["pitcher"]
    t = np.arange(1, 28)
    stats = []
    for th in draws:
        C = th.reshape(B.shape)
        v = xw(C, names, t, xb, xp, 1, 0)
        stats.append([v[9:18].mean() - v[:9].mean(), v[18:].mean() - v[9:18].mean(),
                      xw(C, names, [10], xb, xp, 1, 0, 1, 0)[0] - xw(C, names, [10], xb, xp, 1, 0, 0, 0)[0],
                      xw(C, names, [19], xb, xp, 1, 0, 0, 1)[0] - xw(C, names, [19], xb, xp, 1, 0, 1, 0)[0]])
    s = np.array(stats)
    summ = lambda c: {"mean": s[:, c].mean(), "lo": np.quantile(s[:, c], .025), "hi": np.quantile(s[:, c], .975)}
    out = {"n_pa": len(f), "n_games_pitcher": int(f.groupby(["gid", "pitcher"]).ngroups),
           "n_batters": int(f.batter.nunique()), "n_pitchers": int(f.pitcher.nunique()),
           "D12": summ(0), "D23": summ(1), "jump_2TTO": summ(2), "jump_3TTO": summ(3),
           "slope_positive_bound_active": int((B[names.index("a1")] <= 1e-9).sum())}
    if train_year == 2017:
        k = B.shape[1]
        se = np.sqrt(np.diag(V)).reshape(B.shape)
        i2, i3 = names.index("b2"), names.index("b3")
        lab = ["uBB", "HBP", "1B", "2B", "3B", "HR"]
        out["beta2"] = {lab[j]: [B[i2, j], se[i2, j]] for j in range(k)}
        cov3 = lambda j: np.sqrt(V[i3 * k + j, i3 * k + j] + V[i2 * k + j, i2 * k + j] - 2 * V[i3 * k + j, i2 * k + j])
        out["beta3_minus_beta2"] = {lab[j]: [B[i3, j] - B[i2, j], cov3(j)] for j in range(k)}
        out["table2_hand_home"] = {f"hand{h}_home{m}": float(xw(B, names, t, xb, xp, h, m).mean())
                                   for h in (0, 1) for m in (0, 1)}
        qb = f.x_batter.quantile([.25, .5, .75]).to_numpy()
        qp = f.x_pitcher.quantile([.25, .5, .75]).to_numpy()
        out["table3_quality"] = [[float(xw(B, names, t, b, p, 1, 0).mean()) for p in qp] for b in qb]
        out["tango_raw_by_tto"] = (1000 * f.groupby((f.t - 1) // 9 + 1).woba.mean()).to_dict()
    return out


def main():
    years = [2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    frames = {y: season_frame(y) for y in years}
    res = {"by_season": {y: analyse(frames[y], y) for y in years}}

    kinds = ["continuous", "step", "tto_only", "no_order"]
    preds = []
    ll_tab = {}
    for y in [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]:
        tr = frames[y - 1][frames[y - 1].reached3]
        te = frames[y]  # every starter PA in the next season: no conditioning on how long he lasted
        p = pd.DataFrame({"event_id": te.gid + "-" + te.pitcher + "-" + te.t.astype(str),
                          "event_time": pd.to_datetime(te.date.astype(str)), "season": y,
                          "split": "val" if y <= 2019 else "test", "y": te.woba, "group__gid": te.gid})
        nll = {}
        for k in kinds:
            B, _ = fit(tr, k)
            P = probs(B, X_of(te, k)[0])
            p["mu__" + k] = P @ W
            nll[k] = float(-np.log(P[np.arange(len(te)), te.k.to_numpy()]).mean())
        ll_tab[y] = nll
        preds.append(p)
    p = pd.concat(preds, ignore_index=True)
    res["next_season_multinomial_logloss"] = ll_tab
    # sensitivity of the step estimates (post hoc, in-sample): slope sign constraint and the survivor filter
    sens = {}
    for y in years:
        a = frames[y]
        t = np.arange(1, 28)
        row = {}
        for lab, data, bounded in [("paper_filter_bounded", a[a.reached3], True),
                                   ("paper_filter_free_slope", a[a.reached3], False),
                                   ("all_starts_bounded", a, True), ("all_starts_free_slope", a, False)]:
            B, names = fit(data, "step", bounded=bounded)
            xb, xp = data.x_batter.median(), data.x_pitcher.median()
            v = xw(B, names, t, xb, xp, 1, 0)
            row[lab] = {"D12": v[9:18].mean() - v[:9].mean(), "D23": v[18:].mean() - v[9:18].mean(),
                        "jump_2TTO": xw(B, names, [10], xb, xp, 1, 0, 1, 0)[0] - xw(B, names, [10], xb, xp, 1, 0, 0, 0)[0],
                        "jump_3TTO": xw(B, names, [19], xb, xp, 1, 0, 0, 1)[0] - xw(B, names, [19], xb, xp, 1, 0, 1, 0)[0]}
        sens[y] = row
    res["sensitivity"] = sens
    for lab, f in [("val_2013-2019", p[p.split == "val"]), ("test_2021-2025", p[p.split == "test"])]:
        res[lab] = {"n": len(f), "mse": {k: float(((f.y - f["mu__" + k]) ** 2).mean()) for k in kinds}}
        for k in ["step", "tto_only", "no_order"]:
            res[lab][f"{k}_minus_continuous"] = boot_diff(
                (f.y - f["mu__" + k]) ** 2, (f.y - f.mu__continuous) ** 2, f.group__gid)
    dump("ttop", res)
    save("REP-E22", p, sport="mlb", task="continuous", module="ttop",
         title="Time-through-the-order: continuous decline vs step terms, next-season forecast of PA wOBA",
         models={"continuous": ("multinomial logit, linear batter-sequence number", {}, 1),
                 "step": ("plus 2TTO and 3TTO indicators (Brill et al. model)", {}, 2),
                 "tto_only": ("indicators only, no slope", {}, 1),
                 "no_order": ("no within-game term", {}, 0)},
         baseline="step", primary="continuous", sources=SRC,
         train=(int(sum(frames[y].reached3.sum() for y in [2020, 2021, 2022, 2023, 2024])),
                "previous season, starts reaching a 19th batter"),
         status="Rejected",
         interpretation="The linear-trend-only model (primary) is worse than the model with step terms on 2021-2025: "
                        "the step model's squared error is lower by about 3.5e-5 (0.014%), with an interval "
                        "excluding zero. No such difference in 2013-2019. The effect is real but negligible for "
                        "forecasting. See research/replications/LIT-019.md.",
         weaknesses="MAP with a Laplace approximation, not the authors' MCMC; switch hitters excluded as in the paper; "
                    "squared error of wOBA has very low power for differences this small.")


def slot_design(a, kind):
    X, names = X_of(a, kind)
    slot = (a.t.to_numpy() - 1) % 9
    X = np.column_stack([X] + [(slot == s).astype(float) for s in range(1, 9)])
    names = names + [f"slot{s + 1}" for s in range(1, 9)]
    X[:, names.index("a1")] /= 10
    return X, names


def slot_fit(a, kind, cov=False):
    X, names = slot_design(a, kind)
    Y = np.eye(7)[a.k.to_numpy()]
    p = X.shape[1]

    def obj(th):
        B = th.reshape(p, 6)
        P = probs(B, X)
        return (-np.sum(np.log((P * Y).sum(1) + 1e-300)) + .5 * np.sum(B ** 2),
                (X.T @ (P[:, 1:] - Y[:, 1:]) + B).ravel())

    x0 = np.zeros(p * 6)
    x0[:6] = np.log(np.clip(Y[:, 1:].mean(0), 1e-4, 1) / Y[:, 0].mean())
    B = minimize(obj, x0, jac=True, method="L-BFGS-B",
                 options={"maxiter": 5000, "ftol": 1e-11, "maxcor": 50}).x.reshape(p, 6)
    if not cov:
        return B, names
    P = probs(B, X)[:, 1:]
    H = np.eye(p * 6)
    for i in range(6):
        for j in range(i, 6):
            blk = X.T @ (X * (P[:, i] * ((i == j) - P[:, j]))[:, None])
            H[i::6, j::6] += blk
            if i != j:
                H[j::6, i::6] += blk.T
    return B, names, np.linalg.inv(H)


def lineup_sensitivity():
    """Post hoc: batter sequence number is aliased with lineup slot; refit with slot dummies and a free slope."""
    out, frames = {}, {y: season_frame(y) for y in range(2012, 2026)}
    rng = np.random.default_rng(SEED)
    for y, a in frames.items():
        row = {}
        for lab, data in [("paper_filter", a[a.reached3]), ("all_starts", a)]:
            B, names, V = slot_fit(data, "step", cov=True)
            draws = B.ravel() + rng.standard_normal((600, B.size)) @ np.linalg.cholesky((V + V.T) / 2).T

            def val(C, tt, b2, b3):
                v = np.zeros(len(names))
                v[0] = 1
                v[names.index("a1")] = tt / 10
                v[names.index("b2")], v[names.index("b3")] = b2, b3
                v[names.index("eb")] = data.x_batter.median()
                v[names.index("ep")] = data.x_pitcher.median()
                v[names.index("eh")] = 1
                if (tt - 1) % 9:
                    v[names.index(f"slot{(tt - 1) % 9 + 1}")] = 1
                return 1000 * float(probs(C, v[None, :])[0] @ W)

            row[lab] = {}
            for key, f in [("jump_2TTO", lambda C: val(C, 10, 1, 0) - val(C, 10, 0, 0)),
                           ("jump_3TTO", lambda C: val(C, 19, 0, 1) - val(C, 19, 1, 0)),
                           ("within_tto_slope_per_9_batters", lambda C: val(C, 10, 0, 0) - val(C, 1, 0, 0))]:
                d = np.array([f(th.reshape(B.shape)) for th in draws])
                row[lab][key] = [f(B), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
        out[y] = row
    mean = {k: {m: float(np.mean([v[k][m][0] for y, v in out.items() if y != 2020])) for m in v0}
            for k, v0 in out[2012].items()}
    preds = []
    for y in [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]:
        tr, te = frames[y - 1][frames[y - 1].reached3], frames[y]
        p = {"season": y, "gid": te.gid.to_numpy(), "woba": te.woba.to_numpy()}
        for kind in ("continuous", "step"):
            B, _ = slot_fit(tr, kind)
            P = probs(B, slot_design(te, kind)[0])
            p["mu_" + kind] = P @ W
            p["ll_" + kind] = -np.log(P[np.arange(len(te)), te.k.to_numpy()])
        preds.append(pd.DataFrame(p))
    p = pd.concat(preds, ignore_index=True)
    fc = {}
    for lab, f in [("2013-2019", p[p.season <= 2019]), ("2021-2025", p[p.season >= 2021])]:
        fc[lab] = {"logloss_step_minus_continuous": boot_diff(f.ll_step, f.ll_continuous, f.gid),
                   "mse_step_minus_continuous": boot_diff((f.woba - f.mu_step) ** 2,
                                                          (f.woba - f.mu_continuous) ** 2, f.gid)}
    dump("ttop_lineup_sensitivity", {"by_season": out, "mean_ex2020": mean, "next_season": fc})

if __name__ == "__main__":
    main()
    lineup_sensitivity()
