"""NFL-E01..E07: win probability, margin, totals, key numbers.

`uv run python -m labs.football.games tune`  -> tune on validation only (no test metric is computed)
`uv run python -m labs.football.games`       -> tune, then run the frozen configuration on test and save
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from apex import SEED, experiment, metrics as M
from labs.football import features as F

HERE = Path(__file__).resolve().parent
VAL, TEST = [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025, 2026]
FULL = [c for k in F.GROUPS for c in F.GROUPS[k]]
RUN = "uv run python -m labs.football.games"


def drop(group):
    return [c for c in FULL if c not in F.GROUPS[group]]


def walk(d, cols, seasons, make, target, train_mask, proba=False):
    """Fit on seasons < S, predict season S. Returns predictions aligned to d (NaN elsewhere)."""
    out = np.full(len(d), np.nan)
    X = d[cols].to_numpy(float)
    for s in seasons:
        tr = (d.season < s).to_numpy() & train_mask
        te = (d.season == s).to_numpy()
        sc = StandardScaler().fit(X[tr])
        m = make().fit(sc.transform(X[tr]), target[tr])
        Z = sc.transform(X[te])
        out[te] = m.predict_proba(Z)[:, 1] if proba else m.predict(Z)
    return out


def logit(C):
    return lambda: LogisticRegression(C=C, max_iter=5000)


def xgb(p):
    return lambda: XGBClassifier(**p, subsample=0.8, colsample_bytree=0.8, reg_lambda=5, min_child_weight=20,
                                 n_jobs=2, random_state=SEED, eval_metric="logloss")


def build(cfg, g, agg):
    tf, T, qbv = F.team_features(g, agg, **cfg["team"])
    elo, ratings = F.elo_run(g, **cfg["elo"])
    d = F.design(g, tf, elo)
    return d, T, qbv, ratings


def tune(g, agg):
    """All selection uses seasons <= 2021 only."""
    g = g[g.season <= max(VAL)].reset_index(drop=True)
    y = (g.result > 0).astype(int).to_numpy()
    ok = (g.result != 0).to_numpy()
    isval = g.season.isin(VAL).to_numpy() & ok
    ll = lambda p: M.log_loss(y[isval], p[isval])
    log = {}

    best = min((ll(1 / (1 + 10 ** (-F.elo_run(g, k, h, c)[0] / 400))), k, h, c) for k, h, c in
               itertools.product([14, 20, 26, 34], [25, 35, 45, 55], [0.5, 0.67, 0.8]))
    elo_cfg = {"k": best[1], "hfa": best[2], "carry": best[3]}
    log["elo"] = best[0]

    res = []
    for hl, carry in itertools.product([4, 8, 16], [0.4, 0.6, 0.8]):
        tf = F.team_features(g, agg, hl=hl, carry=carry)[0]
        d = F.design(g, tf, F.elo_run(g, **elo_cfg)[0])
        p = walk(d, F.GROUPS["base"] + F.GROUPS["epa"] + F.GROUPS["record"], VAL, logit(0.1), y, ok, True)
        res.append((ll(p), hl, carry))
    best = min(res)
    team_cfg = {"hl": best[1], "carry": best[2]}
    log["epa_ratings"] = best[0]

    res = []
    for qhl, qk, qp in itertools.product([8, 16, 32], [100, 250, 500], [-0.15, -0.05]):
        tf = F.team_features(g, agg, **team_cfg, qb_hl=qhl, qb_k=qk, qb_prior=qp)[0]
        d = F.design(g, tf, F.elo_run(g, **elo_cfg)[0])
        p = walk(d, FULL, VAL, logit(0.1), y, ok, True)
        res.append((ll(p), qhl, qk, qp))
    best = min(res)
    team_cfg.update(qb_hl=best[1], qb_k=best[2], qb_prior=best[3])
    log["qb_ratings"] = best[0]

    tf = F.team_features(g, agg, **team_cfg)[0]
    d = F.design(g, tf, F.elo_run(g, **elo_cfg)[0])
    qbd = d.d_qbd.to_numpy()
    best = min((ll(1 / (1 + 10 ** (-F.elo_run(g, **elo_cfg, qb_c=c, qb_delta=qbd)[0] / 400))), c)
               for c in [0, 100, 200, 300, 450, 600, 800])
    qb_c = best[1]
    log["elo_qb"] = best[0]

    C = min((ll(walk(d, FULL, VAL, logit(c), y, ok, True)), c) for c in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    log["logit_full"] = C[0]
    res = []
    for depth, n, lr in itertools.product([1, 2, 3], [100, 200, 400], [0.01, 0.03]):
        p = {"max_depth": depth, "n_estimators": n, "learning_rate": lr}
        res.append((ll(walk(d, FULL, VAL, xgb(p), y, ok, True)), depth, n, lr))
    b = min(res)
    log["gbm"] = b[0]
    margin = g.result.to_numpy(float)
    fit_all = np.ones(len(g), bool)
    ra = min((np.mean(np.abs(margin - walk(d, FULL, VAL, lambda a=a: Ridge(alpha=a), margin, fit_all))[g.season.isin(VAL)]), a)
             for a in [1, 10, 30, 100, 300, 1000])[1]
    total = (g.total - 2 * d.lg_pts).to_numpy(float)
    ta = min((np.mean(np.abs(total - walk(d, TOTAL, VAL, lambda a=a: Ridge(alpha=a), total, fit_all))[g.season.isin(VAL)]), a)
             for a in [1, 10, 30, 100, 300, 1000])[1]
    cands = {k: log[k] for k in ("elo", "elo_qb", "logit_full", "gbm")}
    cfg = {"elo": elo_cfg, "team": team_cfg, "qb_c": qb_c, "C": C[1],
           "gbm": {"max_depth": b[1], "n_estimators": b[2], "learning_rate": b[3]},
           "ridge_alpha": ra, "total_alpha": ta, "val_log_loss": log,
           "ledger_model": min(cands, key=cands.get)}
    (HERE / "config.json").write_text(json.dumps(cfg, indent=1))
    return cfg


TOTAL = ["s_off", "s_def", "s_pf", "s_pa", "s_plays", "s_qb", "home", "dome", "wind", "cold"]


def devig(h, a):
    imp = lambda m: np.where(m < 0, -m / (-m + 100), 100 / (m + 100))
    ph, pa = imp(h), imp(a)
    return ph / (ph + pa)


def margin_pmf(mu, sigma, w):
    """Integer margin pmf: discretised Gaussian, optionally reweighted by |margin| key-number weights."""
    x = np.arange(-80, 81)
    pmf = norm.cdf(x + 0.5, mu[:, None], sigma[:, None]) - norm.cdf(x - 0.5, mu[:, None], sigma[:, None])
    pmf = pmf * w[np.abs(x)]
    return x, pmf / pmf.sum(1, keepdims=True)


def key_weights(margin, mu, sigma):
    """Observed / Gaussian-expected frequency of each |margin| on prior seasons, shrunk towards 1."""
    x, pmf = margin_pmf(mu, sigma, np.ones(81))
    exp = np.array([pmf[:, np.abs(x) == k].sum() for k in range(81)])
    obs = np.bincount(np.minimum(np.abs(margin).astype(int), 80), minlength=81).astype(float)
    w = (obs + 10) / (exp + 10)
    w[25:] = 1.0
    return w


def status(sc, effect):
    d = sc["mean"]
    if d >= 0:
        return "Rejected"
    return "Preliminary" if sc["ci95"][1] < 0 and d <= effect else "Inconclusive"


def compare(df, task, base, prim):
    t = df[df.split == "test"]
    y = t.y.to_numpy(float)
    def loss(n):
        if task == "binary":
            return M.log_loss_each(y, t["p__" + n].to_numpy(float))
        return M.crps_gaussian_each(y, t["mu__" + n].to_numpy(float), t["sigma__" + n].to_numpy(float))
    return M.paired_bootstrap(loss(prim) - loss(base), t.event_time.astype(str).str[:10].to_numpy())


def emit(eid, title, hyps, task, df, base, prim, effect, models, weaknesses, next_action,
         ablations=None, run=RUN, extra=""):
    cmp_ = compare(df, task, base, prim)
    st = status(cmp_, effect)
    n = {s: int((df.split == s).sum()) for s in ("val", "test")}
    meta = {
        "id": eid, "agent": "football", "sport": "nfl", "title": title, "hypothesis_ids": hyps, "task": task,
        "dataset": {"sources": ["nflverse-data schedules/games.csv", "nflverse-data pbp 2006-2026",
                                "nflverse-data stats_player 2006-2026"],
                    "n_train": int(df.attrs["n_train"]), "n_val": n["val"], "n_test": n["test"],
                    "train_period": "2006-2017 seasons", "val_period": "2018-2021 seasons",
                    "test_period": "2022-2026 seasons (2026 partial, through 2026-12-13 afternoon)"},
        "models": models, "baseline": base, "primary": prim, "status": st,
        "interpretation": (f"Test loss difference {prim} minus {base}: {cmp_['mean']:+.4f} "
                           f"[95% CI {cmp_['ci95'][0]:+.4f}, {cmp_['ci95'][1]:+.4f}], n={cmp_['n']}; "
                           f"pre-registered minimum effect {effect:+}. Status assigned by rule: {st}. {extra}"),
        "weaknesses": weaknesses, "next_action": next_action, "run_command": run,
    }
    if ablations:
        meta["ablations"] = ablations
    experiment.save(meta, df)
    return cmp_, st


def m(desc, params=None, complexity="low"):
    return {"description": desc, "params": params or {}, "complexity": complexity}


def main():
    g = F.load_games()
    agg = F.load_pbp_agg()
    cfg = tune(g, agg)
    print(json.dumps(cfg, indent=1))
    if "tune" in sys.argv:
        return

    d, *_ = build(cfg, g, agg)
    d = d[d.result.notna()].reset_index(drop=True)
    y = (d.result > 0).astype(float).to_numpy()
    ok = (d.result != 0).to_numpy()
    seasons = VAL + TEST
    C = cfg["C"]
    elo_p = lambda **kw: 1 / (1 + 10 ** (-F.elo_run(d, **{**cfg["elo"], **kw})[0] / 400))

    P = {}
    hr = np.full(len(d), np.nan)
    for s in seasons:
        tr = (d.season < s) & ok & (d.location != "Neutral")
        hr[d.season == s] = y[tr].mean()
    P["home_rate"] = hr
    P["record"] = walk(d, ["home"] + F.GROUPS["record"], seasons, logit(C), y, ok, True)
    P["elo"] = elo_p()
    P["elo_nomov"] = elo_p(mov=False)
    P["elo_noregress"] = elo_p(carry=1.0)
    P["epa"] = walk(d, ["home"] + F.GROUPS["epa"], seasons, logit(C), y, ok, True)
    P["elo_qb"] = elo_p(qb_c=cfg["qb_c"], qb_delta=d.d_qbd.to_numpy())
    P["logit_full"] = walk(d, FULL, seasons, logit(C), y, ok, True)
    for grp in ("record", "epa", "qb", "rest", "travel", "weather"):
        P[f"logit_no_{grp}"] = walk(d, drop(grp), seasons, logit(C), y, ok, True)
    P["gbm"] = walk(d, FULL, seasons, xgb(cfg["gbm"]), y, ok, True)
    P["market"] = devig(d.home_moneyline.to_numpy(float), d.away_moneyline.to_numpy(float))

    d["split"] = np.where(d.season.isin(VAL), "val", "test")
    keep = d.season.isin(seasons).to_numpy() & ok & np.isfinite(P["market"])

    def frame(prefix_cols, mask, yv, n_train):
        f = pd.DataFrame({"event_id": d.game_id, "event_time": d.gameday, "season": d.season, "split": d.split,
                          "y": yv, **prefix_cols,
                          "group__game_type": np.where(d.game_type == "REG", "regular", "playoff")})
        f = f[mask].reset_index(drop=True)
        f.attrs["n_train"] = n_train
        return f

    n_train = int(((d.season <= 2017) & ok).sum())
    win = lambda names: frame({f"p__{n}": P[n] for n in names}, keep, y, n_train)
    desc = {
        "home_rate": m("constant home win rate from prior seasons"),
        "record": m("logistic on EWMA win rate and point differential", {"C": C}),
        "elo": m("Elo with margin-of-victory multiplier and offseason regression", cfg["elo"]),
        "elo_nomov": m("Elo without MOV multiplier", cfg["elo"]),
        "elo_noregress": m("Elo without offseason regression", cfg["elo"]),
        "epa": m("logistic on opponent-adjusted EWMA EPA and success rate", cfg["team"]),
        "elo_qb": m("Elo plus starting-QB value change", {**cfg["elo"], "qb_c": cfg["qb_c"]}),
        "logit_full": m("logistic on Elo, record, EPA, QB, rest, travel, weather/roof", {"C": C}, "medium"),
        "gbm": m("xgboost on the same features", cfg["gbm"], "high"),
        "market": m("BENCHMARK ONLY: de-vigged closing moneyline (never a feature)"),
    }
    for grp in ("record", "epa", "qb", "rest", "travel", "weather"):
        desc[f"logit_no_{grp}"] = m(f"logit_full without the {grp} group", {"C": C}, "medium")
    pick = lambda names: {n: desc[n] for n in names}
    weak = ("Starting QB and temperature/wind come from the final schedule file (observed, not forecast). No injury "
            "information beyond the starting QB. About five test seasons; games on one day are clustered. "
            "Hyperparameters tuned on one 4-season validation window.")

    def mkt(names, base):
        f = win([*names, "market"])
        c = compare(f, "binary", base, "market")
        return (f"Closing-market benchmark minus {base}: {c['mean']:+.4f} "
                f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}].")

    n1 = ["home_rate", "record", "elo", "elo_nomov", "elo_noregress", "epa", "market"]
    emit("NFL-E01", "Home win probability: home rate, record, Elo, EPA ladder", ["NFL-H01", "NFL-H02", "NFL-H03"],
         "binary", win(n1), "home_rate", "elo", -0.010, pick(n1), weak, "Audit; add preseason roster priors.",
         ablations=[{"removed": "MOV multiplier", "model": "elo_nomov", "note": "compare with elo"},
                    {"removed": "offseason regression", "model": "elo_noregress", "note": "compare with elo"}],
         extra=mkt(["elo"], "elo"))
    n2 = ["elo", "logit_full", *[f"logit_no_{k}" for k in ("record", "epa", "qb", "rest", "travel", "weather")], "market"]
    abl = win(n2)
    deltas = []
    for k in ("record", "epa", "qb", "rest", "travel", "weather"):
        c = compare(abl, "binary", "logit_full", f"logit_no_{k}")
        deltas.append(f"no_{k} {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]")
    emit("NFL-E02", "Home win probability: full logistic model and feature-group ablations",
         ["NFL-H04", "NFL-H06", "NFL-H07", "NFL-H08", "NFL-H09"], "binary", abl, "elo", "logit_full", -0.005, pick(n2),
         weak, "Audit; test forecast (not observed) weather.",
         ablations=[{"removed": k, "model": f"logit_no_{k}", "note": "loss change when group removed"}
                    for k in ("record", "epa", "qb", "rest", "travel", "weather")],
         extra="Ablation log-loss change (positive = group helps): " + "; ".join(deltas) + ". " + mkt(["logit_full"], "logit_full"))
    n3 = ["logit_full", "gbm", "market"]
    emit("NFL-E03", "Home win probability: gradient boosting vs logistic", ["NFL-H10"], "binary", win(n3),
         "logit_full", "gbm", -0.005, pick(n3), weak, "No further tree tuning without new features.")
    n4 = ["elo", "elo_qb", "market"]
    emit("NFL-E04", "Home win probability: starting-QB adjusted Elo", ["NFL-H05"], "binary", win(n4),
         "elo", "elo_qb", -0.005, pick(n4), weak, "Add depth-chart based QB priors for rookies.",
         extra=mkt(["elo_qb"], "elo_qb"))

    # ---- margin
    margin = d.result.to_numpy(float)
    total = d.total.to_numpy(float)
    every = np.ones(len(d), bool)
    ridge = lambda a: (lambda: Ridge(alpha=a))

    def sig(mu, target):
        """Residual sd of each model's walk-forward predictions on strictly earlier seasons."""
        out = np.full(len(d), np.nan)
        for s in seasons:
            out[d.season == s] = np.std(target[(d.season < s) & np.isfinite(mu)] - mu[(d.season < s) & np.isfinite(mu)])
        return out

    def preds(cols, target, alpha):
        return walk(d, cols, range(2010, 2027), ridge(alpha), target, every)

    def constant(target):
        mu = np.full(len(d), np.nan)
        for s in range(2010, 2027):
            mu[d.season == s] = target[d.season < s].mean()
        return mu

    MU = {"constant": constant(margin), "ridge_margin": preds(FULL, margin, cfg["ridge_alpha"]),
          "market": d.spread_line.to_numpy(float)}
    for grp in ("epa", "qb", "rest", "travel", "weather"):
        MU[f"ridge_no_{grp}"] = preds(drop(grp), margin, cfg["ridge_alpha"])
    SD = {k: sig(v, margin) for k, v in MU.items()}
    mk = d.season.isin(seasons).to_numpy()
    mf = frame({**{f"mu__{k}": v for k, v in MU.items()}, **{f"sigma__{k}": v for k, v in SD.items()}},
               mk, margin, int((d.season <= 2017).sum()))

    # discrete / key-number margin distribution (walk-forward weights)
    mu, sd = MU["ridge_margin"], SD["ridge_margin"]
    W = {}
    for s in seasons:
        tr = (d.season < s).to_numpy() & np.isfinite(mu)
        sd_tr = np.full(tr.sum(), np.std(margin[tr] - mu[tr]))
        W[s] = key_weights(margin[tr], mu[tr], sd_tr)
    sub = d[mk].reset_index(drop=True)
    res = {k: {n: np.zeros(len(sub)) for n in ("crps", "logscore", "cov50", "cov80", "cov95")}
           | {"abs": np.zeros((len(sub), 4))} for k in ("gaussian_disc", "keynumber")}
    keys = [3, 6, 7, 10]
    for s in seasons:
        idx = np.where(sub.season == s)[0]
        yy = sub.result.to_numpy(int)[idx]
        for name, w in (("gaussian_disc", np.ones(81)), ("keynumber", W[s])):
            x, pmf = margin_pmf(mu[mk][idx], sd[mk][idx], w)
            cdf = pmf.cumsum(1)
            r = res[name]
            r["crps"][idx] = ((cdf - (x[None, :] >= yy[:, None])) ** 2).sum(1)
            r["logscore"][idx] = -np.log(np.clip(pmf[np.arange(len(yy)), yy + 80], 1e-12, None))
            for lvl in (50, 80, 95):
                lo = x[(cdf >= (1 - lvl / 100) / 2).argmax(1)]
                hi = x[(cdf >= 1 - (1 - lvl / 100) / 2).argmax(1)]
                r[f"cov{lvl}"][idx] = (yy >= lo) & (yy <= hi)
            for j, k in enumerate(keys):
                r["abs"][idx, j] = pmf[:, np.abs(x) == k].sum(1)
    tst = (sub.split == "test").to_numpy()
    disc = {n: {k: float(v[tst].mean()) for k, v in r.items() if k != "abs"} for n, r in res.items()}
    for k in ("crps", "logscore"):
        disc[f"delta_{k}"] = M.paired_bootstrap(res["keynumber"][k][tst] - res["gaussian_disc"][k][tst],
                                                sub.gameday[tst].to_numpy())
    (HERE / "discrete_margin.json").write_text(json.dumps(disc, indent=1))

    mmodels = {k: m("walk-forward ridge on margin" if k.startswith("ridge") else k, {"alpha": cfg["ridge_alpha"]})
               for k in MU}
    mmodels["constant"] = m("prior-season mean home margin, Gaussian")
    mmodels["market"] = m("BENCHMARK ONLY: closing spread with prior-season residual sd")

    def crps_delta(f, base, prim):
        c = compare(f, "continuous", base, prim)
        return f"{prim} {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]"

    dl = disc["delta_logscore"]
    dc = disc["delta_crps"]
    emit("NFL-E05", "Home margin distribution (Gaussian)", ["NFL-H11"], "continuous", mf, "constant",
         "ridge_margin", -0.20, mmodels, weak + " Constant sigma.", "Audit; model heteroskedasticity.",
         ablations=[{"removed": k, "model": f"ridge_no_{k}", "note": "CRPS change when group removed"}
                    for k in ("epa", "qb", "rest", "travel", "weather")],
         extra=("CRPS change vs ridge_margin when removed: "
                + "; ".join(crps_delta(mf, "ridge_margin", f"ridge_no_{k}") for k in ("epa", "qb", "rest", "travel", "weather"))
                + f". Closing spread: {crps_delta(mf, 'ridge_margin', 'market')}. Separate discrete metric (test): "
                f"key-number minus discretised Gaussian CRPS {dc['mean']:+.4f} [{dc['ci95'][0]:+.4f},{dc['ci95'][1]:+.4f}], "
                f"exact-margin log score {dl['mean']:+.4f} [{dl['ci95'][0]:+.4f},{dl['ci95'][1]:+.4f}]."))

    # ---- totals
    base_total = 2 * d.lg_pts.to_numpy(float)
    resid = total - base_total
    TM = {"constant": base_total,
          "ridge_total": base_total + preds(TOTAL, resid, cfg["total_alpha"]),
          "ridge_no_weather": base_total + preds([c for c in TOTAL if c not in ("dome", "wind", "cold")], resid, cfg["total_alpha"]),
          "ridge_no_epa": base_total + preds([c for c in TOTAL if c not in ("s_off", "s_def")], resid, cfg["total_alpha"]),
          "ridge_no_qb": base_total + preds([c for c in TOTAL if c != "s_qb"], resid, cfg["total_alpha"]),
          "market": d.total_line.to_numpy(float)}
    tsd = {k: sig(v, total) for k, v in TM.items()}
    tf_ = frame({**{f"mu__{k}": v for k, v in TM.items()}, **{f"sigma__{k}": v for k, v in tsd.items()}},
                mk, total, int((d.season <= 2017).sum()))
    tmodels = {k: m("walk-forward ridge on total minus trailing league mean", {"alpha": cfg["total_alpha"]}) for k in TM}
    tmodels["constant"] = m("trailing league mean total, Gaussian")
    tmodels["market"] = m("BENCHMARK ONLY: closing total with prior-season residual sd")
    emit("NFL-E06", "Total points distribution (Gaussian)", ["NFL-H09", "NFL-H12"], "continuous", tf_, "constant",
         "ridge_total", -0.10, tmodels, weak, "Use forecast weather and pace/neutral-script features.",
         ablations=[{"removed": k, "model": f"ridge_no_{k}", "note": "CRPS change when group removed"}
                    for k in ("weather", "epa", "qb")],
         extra=("CRPS change vs ridge_total when removed: "
                + "; ".join(crps_delta(tf_, "ridge_total", f"ridge_no_{k}") for k in ("weather", "epa", "qb"))
                + f". Closing total: {crps_delta(tf_, 'ridge_total', 'market')}."))

    # ---- key numbers as a scorer-computable binary task
    rows = []
    for j, k in enumerate(keys):
        rows.append(pd.DataFrame({"event_id": sub.game_id + f"_abs{k}", "event_time": sub.gameday,
                                  "season": sub.season, "split": sub.split,
                                  "y": (sub.result.abs() == k).astype(float),
                                  "p__gaussian_disc": res["gaussian_disc"]["abs"][:, j],
                                  "p__keynumber": res["keynumber"]["abs"][:, j], "group__key": str(k)}))
    kf = pd.concat(rows).reset_index(drop=True)
    kf.attrs["n_train"] = int((d.season <= 2017).sum()) * 4
    emit("NFL-E07", "Exact key-number margin probabilities (3, 6, 7, 10)", ["NFL-H11"], "binary", kf,
         "gaussian_disc", "keynumber", -0.005,
         {"gaussian_disc": m("discretised Gaussian with ridge mean"),
          "keynumber": m("Gaussian reweighted by prior-season |margin| frequency ratios")},
         "Four events per game are dependent (clustered by date). Weights are unconditional on the spread size. "
         "Scoring rules changes (PAT distance 2015, kickoff rules) shift key-number frequencies.",
         "Condition key-number weights on expected margin and total.")
    print(json.dumps(disc, indent=1))


if __name__ == "__main__":
    main()
