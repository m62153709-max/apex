"""TEN-E17..E26 (Phase III dynamic ability).  Stages:
  uv run python -m labs.tennis.phase3.experiments --stage val    # selection on 2021-2023 only
  uv run python -m labs.tennis.phase3.experiments --stage test   # after tennis_phase3_prereg.md: frozen spec, test once
Requires data/processed/tennis_p3/ratings_<tour>.json (tune_ratings).
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from apex import PROCESSED, experiment, metrics as M
from labs.tennis import common as C
from labs.tennis.phase2 import experiments as P2, model as P
from labs.tennis.phase3 import dyn, elo3, prep, sets as S3

DIR3 = PROCESSED / "tennis_p3"
IDS = {"atp": dict(win="TEN-E17", sa="TEN-E19", tot="TEN-E21", sets="TEN-E23", old="TEN-E25"),
       "wta": dict(win="TEN-E18", sa="TEN-E20", tot="TEN-E22", sets="TEN-E24", old="TEN-E26")}
E3C, DYC = ["e3_o", "e3_z", "e3_bo5"], ["d_z", "d_o", "d_zsd"]
B0C = P2.STRONG_COLS
B1C = C.FEATURES + E3C
C1C = B1C + DYC
CGRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
EPS = 1e-6


def sig(z):
    return np.clip(1 / (1 + np.exp(-z)), EPS, 1 - EPS)


# ------------------------------------------------------------------ tables
def base(tour):
    """Phase II table (Phase I features, margin Elo, state-space) + matches + serve-state predictions, cached."""
    cfg = json.loads(P2.CFG.read_text())[tour]
    path = DIR3 / f"{tour}_base.parquet"
    if path.exists():
        t = pd.read_parquet(path)
        pred = np.load(DIR3 / f"{tour}_sspred.npy")
        d = P.matches(tour)
        ctx = {"d": d, "pred": pred, "key": P.key_index(t.best_of, t.level, t.season), "T": P.tables(), "cfg": cfg}
        return t, ctx
    t, ctx = P2.prepare(tour, cfg)
    DIR3.mkdir(parents=True, exist_ok=True)
    t.to_parquet(path, index=False)
    np.save(DIR3 / f"{tour}_sspred.npy", ctx["pred"])
    return t, ctx


def add_ratings(t, d, rat):
    A = prep.arrays(d)
    e, dy = elo3.run(A, rat["elo"]["hp"]), dyn.run(A, rat["dyn"]["hp"])
    bo5 = (t.best_of == 5).to_numpy(float)
    t["e3_o"], t["e3_z"], t["e3_bo5"] = e["mu_o_A"], e["z_A"], e["z_A"] * bo5
    t["d_z"], t["d_o"], t["d_zsd"] = dy["z_A"], dy["mu_o_A"], dy["z_A"] * np.sqrt(dy["var"])
    t["p_e3"], t["p_dyn"] = sig(rat["elo"]["tau"] * e["z_A"]), sig(rat["dyn"]["tau"] * dy["z_A"])
    t["n_min"] = np.minimum(dy["n_w"], dy["n_l"])  # matches already in the record for the less experienced player
    return A, dy


def tune_c(t, cols):
    _, va, _ = P2.masks(t)
    y = t.y.to_numpy(float)[va]
    return min(CGRID, key=lambda c: M.log_loss(y, P2.fit_predict(t, cols, 2021, c)[va]))


def win_preds(t, cfg3, first):
    return {"logit_p2": P2.fit_predict(t, B0C, first, cfg3["c_b0"]),
            "logit_e3": P2.fit_predict(t, B1C, first, cfg3["c_b1"]),
            "logit_dyn": P2.fit_predict(t, C1C, first, cfg3["c_c1"]),
            "logit_ss": P2.fit_predict(t, P2.SS_COLS, first, cfg3["c_ss"]),
            "e3_cal": t.p_e3.to_numpy(), "dyn_cal": t.p_dyn.to_numpy()}


# ------------------------------------------------------------------ totals and set scores
def sets_won(score):
    sw = sl = 0
    for tok in str(score).split():
        import re
        m = re.match(r"^(\[?)(\d+)-(\d+)\]?(\(\d+\))?$", tok)
        if m:
            a, b = int(m.group(2)), int(m.group(3))
            sw += a > b
            sl += b > a
    return sw, sl


def cell_pmf(bins, groups, fit, mask, outcomes, k, shrink):
    """Shrunk empirical distribution of `outcomes` (0..k-1) by (bin, group) with the bin-only parent as prior."""
    out = np.zeros((mask.sum(), k))
    cache = {}
    f_b, f_g, f_o = bins[fit], groups[fit], outcomes[fit]
    for r, (b, g) in enumerate(zip(bins[mask], groups[mask])):
        if (b, g) not in cache:
            par = np.bincount(f_o[f_b == b], minlength=k).astype(float)
            par = (par + 1) / (par.sum() + k)
            cell = np.bincount(f_o[(f_b == b) & (f_g == g)], minlength=k).astype(float)
            cache[(b, g)] = (cell + shrink * par) / (cell.sum() + shrink)
        out[r] = cache[(b, g)]
    return out


def cond2(t, p, fit, te, nb, shrink, nb2=3):
    """Strongest simple totals baseline: games pmf by closeness x expected serve level (Phase I serve estimates) x best-of x surface."""
    close = np.abs(p - 0.5)
    e1 = np.quantile(close[fit], np.linspace(0, 1, nb + 1)[1:-1])
    lvl = (t.spa + t.spb).to_numpy()
    e2 = np.quantile(lvl[fit], np.linspace(0, 1, nb2 + 1)[1:-1])
    b = np.searchsorted(e1, close) * 10 + np.searchsorted(e2, lvl)
    g = (t.best_of.astype(str) + t.surface).to_numpy()
    games = np.minimum(t.games.to_numpy().astype(int), P.K - 1)
    return cell_pmf(b, g, fit, te, games, P.K, shrink)


def temper(pmf, T):
    q = np.power(np.maximum(pmf, 1e-300), 1.0 / T)
    return q / q.sum(1, keepdims=True)


def dist_cols(T, key, pred, cg, cl, shift, cols, order=7, chunk=1000):
    out = []
    for s in range(0, len(key), chunk):
        a, b, w = P.nodes(pred[s:s + chunk], cg, cl, order)
        if shift is not None:
            a, b = a + shift[s:s + chunk, None], b - shift[s:s + chunk, None]
        out.append(P.integrate(T, key[s:s + chunk], a, b, w, cols))
    return np.concatenate(out)


def fav_swap(pm, fav_is_a):
    """Move category probabilities between 'favourite' and A orientation (blocks of 3 swap when fav is B)."""
    out = pm.copy()
    sw = ~fav_is_a
    out[sw] = np.concatenate([pm[sw, 3:], pm[sw, :3]], axis=1)
    return out


def sset(pm):
    u = np.full(6, 1 / 6)
    return (1 - 1e-4) * np.clip(pm, 0, 1) + 1e-4 * u


def set_cat(t, d):
    sw_sl = np.array([sets_won(s) for s in d.score])
    loser = np.minimum(sw_sl[:, 1], 2)
    return np.where(t.y.to_numpy() == 1, loser, 3 + loser)


def totals_sets_models(t, ctx, p_base, p_ss, p_dyn, cfg3, split):
    """All totals / set-score distributions for rows of `split` (completed standard-format matches)."""
    cfgp = ctx["cfg"]
    T, key, pred = ctx["T"], ctx["key"], ctx["pred"]
    ok = (t.completed & t.standard).to_numpy()
    first = C.SPLIT_YEARS[split][0]
    fit = ok & ((t.season >= 2005) & (t.season < first)).to_numpy()
    te = ok & t.season.isin(C.SPLIT_YEARS[split]).to_numpy()
    T3 = S3.table()
    games = {}
    g = {"cond_b": P2.elo_cond(t, p_base, fit, te, cfg3["nb"], cfg3["sh"])}
    g["cond2"] = (None, cond2(t, p_base, fit, te, cfg3["nb2"], cfg3["sh2"]))
    for name, pa in (("ss_p2", p_ss), ("dyn", p_dyn)):
        sh = P.anchor_shift(T, key[te], pred[te], pa[te], cfgp["c_gap"], cfgp["c_level"])
        pdc, pmf = P.distributions(T, key[te], pred[te], cfgp["c_gap"], cfgp["c_level"], 7, sh)[1:]
        g[name] = (pdc, pmf)
        g[name + "_sh"] = sh
    g["dyn_T"] = (g["dyn"][0], temper(g["dyn"][1], cfg3["T"]))
    out = {n: (v[0], P2.smooth(v[1])) for n, v in g.items() if not n.endswith("_sh")}
    # set scores
    cat_all = set_cat(t, ctx["d"])
    close = np.abs(p_base - 0.5)
    edges = np.quantile(close[fit], np.linspace(0, 1, cfg3["nbs"] + 1)[1:-1])
    bins = np.searchsorted(edges, close)
    fav_is_a = p_base >= 0.5
    cat_fav = np.where(fav_is_a, cat_all, np.where(cat_all < 3, cat_all + 3, cat_all - 3))
    grp = (t.best_of.astype(str)).to_numpy()
    cs = fav_swap(cell_pmf(bins, grp, fit, te, cat_fav, 6, cfg3["shs"]), fav_is_a[te])
    sets = {"cond_s": sset(cs)}
    for name, pa in (("ss_p2", p_ss), ("dyn", p_dyn)):
        sh = g[name + "_sh"]
        pm = dist_cols(T3, key[te], pred[te], cfg3["sg"], cfg3["sl"], sh, range(1, 7))
        sets[name + "_s"] = sset(pm / pm.sum(1, keepdims=True))
    return te, out, sets, cat_all[te]


def tune_ts(t, ctx, wv, cfg3):
    """Validation-only tuning of totals and set-score baselines and challenger temperature / scales."""
    cfgp, T, key, pred = ctx["cfg"], ctx["T"], ctx["key"], ctx["pred"]
    ok = (t.completed & t.standard).to_numpy()
    fit = ok & ((t.season >= 2005) & (t.season <= 2020)).to_numpy()
    te = ok & t.season.isin(C.SPLIT_YEARS["val"]).to_numpy()
    g = np.minimum(t.games.to_numpy()[te].astype(int), P.K - 1)
    crps = lambda pmf: float(M.pmf_scores(g, P2.smooth(pmf))[0].mean())
    pb = wv["base"]
    cfg3["nb"], cfg3["sh"] = min(itertools.product((2, 4, 6, 10, 15, 25, 40), (20.0, 100.0, 400.0, 1500.0)),
                                 key=lambda x: crps(P2.elo_cond(t, pb, fit, te, *x)[1]))
    cfg3["nb2"], cfg3["sh2"] = min(itertools.product((2, 3, 4, 6, 10), (5.0, 20.0, 100.0, 400.0, 1500.0)),
                                   key=lambda x: crps(cond2(t, pb, fit, te, *x)))
    sh = P.anchor_shift(T, key[te], pred[te], wv["logit_dyn"][te], cfgp["c_gap"], cfgp["c_level"])
    pmf = P.distributions(T, key[te], pred[te], cfgp["c_gap"], cfgp["c_level"], 7, sh)[2]
    r = minimize_scalar(lambda x: crps(temper(pmf, x)), bounds=(0.6, 2.0), method="bounded", options={"xatol": 1e-3})
    cfg3["T"] = float(r.x)
    # set scores
    cat = set_cat(t, ctx["d"])
    close = np.abs(pb - 0.5)
    fav = pb >= 0.5
    cat_fav = np.where(fav, cat, np.where(cat < 3, cat + 3, cat - 3))
    grp = t.best_of.astype(str).to_numpy()

    def logs(pm):
        return float(-np.log(sset(pm)[np.arange(te.sum()), cat[te]]).mean())

    best = None
    for nb, shs in itertools.product((2, 4, 6, 10, 15, 25, 40), (5.0, 20.0, 100.0, 400.0, 1500.0)):
        edges = np.quantile(close[fit], np.linspace(0, 1, nb + 1)[1:-1])
        bins = np.searchsorted(edges, close)
        v = logs(fav_swap(cell_pmf(bins, grp, fit, te, cat_fav, 6, shs), fav[te]))
        if best is None or v < best[0]:
            best = (v, nb, shs)
    cfg3["nbs"], cfg3["shs"] = best[1], best[2]
    T3 = S3.table()
    best = None
    for sg, sl in itertools.product((0.0, 1.0, 2.0, 3.0, 4.0, 6.0), (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 9.0)):
        pm = dist_cols(T3, key[te], pred[te], sg, sl, sh, range(1, 7))
        v = logs(pm / pm.sum(1, keepdims=True))
        if best is None or v < best[0]:
            best = (v, sg, sl)
    cfg3["sg"], cfg3["sl"] = best[1], best[2]
    return cfg3


# ------------------------------------------------------------------ calibration by history length
def slope_int(y, p):
    z = np.log(p / (1 - p))
    from scipy.optimize import minimize
    f = lambda b: float(np.mean(np.logaddexp(0, -(2 * y - 1) * (b[0] + b[1] * z))))
    r = minimize(f, [0.0, 1.0], method="Nelder-Mead")
    return float(r.x[1]), float(r.x[0])


def calib_table(t, mask, preds, buckets=((0, 10), (10, 30), (30, 100), (100, 10 ** 9))):
    rows = []
    y = t.y.to_numpy(float)
    nm = t.n_min.to_numpy()
    for lo, hi in buckets:
        m = mask & (nm >= lo) & (nm < hi)
        if m.sum() < 50:
            continue
        for n, p in preds.items():
            sl, ic = slope_int(y[m], np.clip(p[m], EPS, 1 - EPS))
            rows.append({"min_matches": f"{lo}-{hi}", "n": int(m.sum()), "model": n,
                         "log_loss": M.log_loss(y[m], p[m]), "ece": M.ece(y[m], p[m]), "slope": sl, "intercept": ic})
    return rows


def beta_cal(p_fit, y_fit, p_apply):
    """Beta calibration (Kull et al. 2017): logit q = c + a log p - b log(1-p), by max likelihood (3 parameters)."""
    from scipy.optimize import minimize
    X = lambda p: np.column_stack([np.ones(len(p)), np.log(np.clip(p, EPS, 1)), -np.log(np.clip(1 - p, EPS, 1))])
    Xf, s = X(p_fit), 2 * y_fit - 1
    r = minimize(lambda w: float(np.mean(np.logaddexp(0, -s * (Xf @ w)))), [0.0, 1.0, 1.0], method="BFGS")
    return sig(X(p_apply) @ r.x)


def temp_cal(p_fit, y_fit, p_apply):
    z = np.log(p_fit / (1 - p_fit))
    s = 2 * y_fit - 1
    r = minimize_scalar(lambda a: float(np.mean(np.logaddexp(0, -s * a * z))), bounds=(0.3, 3), method="bounded")
    return sig(r.x * np.log(p_apply / (1 - p_apply)))


# ------------------------------------------------------------------ main
def load_rat(tour):
    return json.loads((DIR3 / f"ratings_{tour}.json").read_text())


def val_stage(tour, cfgs):
    rat = load_rat(tour)
    t, ctx = base(tour)
    A, dy = add_ratings(t, ctx["d"], rat)
    cfg3 = {"c_b0": tune_c(t, B0C), "c_b1": tune_c(t, B1C), "c_c1": tune_c(t, C1C), "c_ss": tune_c(t, P2.SS_COLS)}
    _, va, _ = P2.masks(t)
    y = t.y.to_numpy(float)[va]
    wv = win_preds(t, cfg3, 2021)
    print(f"== {tour} cfg {cfg3}")
    for n, p in wv.items():
        print(f"  win {n:10s} val log loss {M.log_loss(y, p[va]):.4f}")
    cfg3["base_name"] = min(("logit_p2", "logit_e3"), key=lambda n: M.log_loss(y, wv[n][va]))
    wv["base"] = wv[cfg3["base_name"]]
    cfg3 = tune_ts(t, ctx, wv, cfg3)
    te, out, sets, cat = totals_sets_models(t, ctx, wv["base"], wv["logit_ss"], wv["logit_dyn"], cfg3, "val")
    g = np.minimum(t.games.to_numpy()[te].astype(int), P.K - 1)
    sc = {n: P2.games_scores(pmf, g)["crps"] for n, (_, pmf) in out.items()}
    ss = {n: float(-np.log(p[np.arange(len(cat)), cat]).mean()) for n, p in sets.items()}
    cfg3["val_games_crps"], cfg3["val_sets_logscore"] = sc, ss
    cfg3["totals_base"] = min(("cond_b", "cond2", "ss_p2"), key=sc.get)
    cfg3["sets_base"] = min(("cond_s", "ss_p2_s"), key=ss.get)
    print("  games CRPS", {k: round(v, 4) for k, v in sc.items()})
    print("  sets log score", {k: round(v, 4) for k, v in ss.items()})
    print("  cfg3", cfg3)
    cfg3["val_win_ll"] = {n: M.log_loss(y, p[va]) for n, p in wv.items()}
    cfg3["val_calibration"] = calib_table(t, va, {n: wv[n] for n in ("logit_e3", "logit_dyn", "e3_cal", "dyn_cal")})
    cfgs[tour] = cfg3


def frame(t, mask, split, y):
    return P2.frame(t, mask, split, y)


def save_exp(eid, tour, title, task, preds, base_n, prim_n, names, desc, min_effect, loss, hyps, t, cfg3, extra, n_var, sel):
    d = preds[preds.split == "test"]
    b = M.paired_bootstrap(loss(d, prim_n) - loss(d, base_n), pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy())
    status = ("Preliminary" if b["ci95"][1] < 0 and -b["mean"] >= min_effect else
              "Rejected" if b["ci95"][0] > 0 or -b["ci95"][0] < min_effect else "Inconclusive")
    txt = (f"Test difference {prim_n} minus {base_n}: {b['mean']:+.4f} (95% tournament-week-clustered CI "
           f"{b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f}, p={b['p']:.3f}); minimum meaningful effect {min_effect}. {extra}")
    experiment.save({
        "id": eid, "agent": "tennis", "sport": "tennis", "phase": 3, "title": f"{tour.upper()} {title}",
        "hypothesis_ids": hyps, "task": task, "baseline": base_n, "primary": prim_n,
        "models": {n: {"description": desc.get(n, n), "params": cfg3, "complexity": 1} for n in names},
        "dataset": {"sources": P2.SOURCES, "n_train": int(P2.masks(t)[0].sum()), "n_val": int((preds.split == "val").sum()),
                    "n_test": int(len(d)), "train_period": "2005-2023 for test fits (ratings warm-up from 2000)",
                    "val_period": "2021-2023", "test_period": f"2024-01 to {t.event_time.max():%Y-%m-%d}"},
        "status": status, "interpretation": txt,
        "weaknesses": ["Previously examined seasons: 2024-2026 test data were seen in Phase I/II and by the audit; not a clean holdout.",
                       "Rating hyper-parameters tuned on seasons 2014-2023 (rolling window before test); logistic C and totals/sets "
                       "settings on 2021-2023 validation.", "Tournament-start dates only; no injuries/withdrawals; no qualifying/Challenger history.",
                       "Diagonal assumed-density filter ignores posterior covariances between components."],
        "n_variants_tried": n_var, "selection_data": sel,
        "next_action": "Independent audit; prospective scoring only after audit and director approval.",
        "run_command": "uv run python -m labs.tennis.phase3.tune_ratings --tour {atp,wta}; "
                       "uv run python -m labs.tennis.phase3.experiments --stage val; ... --stage test"}, preds)
    print(eid, status, txt)
    return {"id": eid, "status": status, **b}


def test_stage(tour, cfgs):
    cfg3 = cfgs[tour]
    rat = load_rat(tour)
    t, ctx = base(tour)
    add_ratings(t, ctx["d"], rat)
    _, va, tm = P2.masks(t)
    n_var = rat["dyn"]["evals"] + rat["elo"]["evals"] + 40
    sel = "ratings: 2014-2023 calibrated log loss; stacks/totals/sets: 2021-2023 validation"
    ids, res = IDS[tour], []
    wv, wt = win_preds(t, cfg3, 2021), win_preds(t, cfg3, 2024)
    for w in (wv, wt):
        w["base"] = w[cfg3["base_name"]]
    ll = lambda d, n: M.log_loss_each(d.y.to_numpy(float), d[f"p__{n}"].to_numpy(float))
    frames = []
    for split, mask, w in (("val", va, wv), ("test", tm, wt)):
        f = frame(t, mask, split, t.y.to_numpy()[mask])
        for n, p in w.items():
            f[f"p__{n}"] = p[mask]
        frames.append(f)
    win = pd.concat(frames, ignore_index=True)
    dt = win[win.split == "test"]
    cl = dt.event_time.dt.strftime("%Y-%m-%d").to_numpy()
    sec = []
    for a, b in (("logit_dyn", "logit_p2"), ("logit_dyn", "logit_e3"), ("logit_e3", "logit_p2"), ("logit_dyn", "logit_ss"),
                 ("dyn_cal", "e3_cal")):
        r = M.paired_bootstrap(ll(dt, a) - ll(dt, b), cl)
        sec.append(f"{a}-{b} {r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
    D = {"logit_p2": "Phase II strong logistic", "logit_e3": "Phase I features + retuned margin Elo (same information as challenger)",
         "logit_dyn": "logit_e3 + Bayesian dynamic-ability features", "logit_ss": "Phase II state-space logistic",
         "e3_cal": "Tuned Elo, scale-calibrated", "dyn_cal": "Dynamic filter, scale-calibrated", "base": "chosen baseline"}
    res.append(save_exp(ids["win"], tour, "winner: dynamic-ability features added to the tuned logistic", "binary", win, cfg3["base_name"],
                        "logit_dyn", list(wt), D, 0.002, ll, ["TEN-H20", "TEN-H21"], t, cfg3, "Secondary: " + "; ".join(sec) + ".", n_var, sel))
    res.append(save_exp(ids["sa"], tour, "winner, stand-alone ratings: dynamic filter vs tuned Elo", "binary", win, "e3_cal", "dyn_cal",
                        list(wt), D, 0.002, ll, ["TEN-H20"], t, cfg3, "Same search, window and budget for both.", n_var, sel))
    # calibration by history length (secondary, saved in the summary json)
    cal = calib_table(t, tm, {n: wt[n] for n in ("logit_e3", "logit_dyn", "e3_cal", "dyn_cal")})
    yv, yt = t.y.to_numpy(float)[va], t.y.to_numpy(float)[tm]
    for n in ("logit_dyn", "dyn_cal"):
        for cname, fn in (("temp", temp_cal), ("beta", beta_cal)):
            q = np.zeros(len(t))
            q[tm] = fn(np.clip(wv[n][va], EPS, 1 - EPS), yv, np.clip(wt[n][tm], EPS, 1 - EPS))
            cal += [{**r, "model": f"{n}+{cname}"} for r in calib_table(t, tm, {"x": q})]
    # totals and sets
    fr_t, fr_s = [], []
    for split in ("val", "test"):
        w = wv if split == "val" else wt
        te, out, sets, cat = totals_sets_models(t, ctx, w["base"], w["logit_ss"], w["logit_dyn"], cfg3, split)
        g = frame(t, te, split, t.games.to_numpy()[te])
        for n, (pdc, pmf) in out.items():
            g[f"pmf__{n}"] = list(np.round(pmf / pmf.sum(1, keepdims=True), 7))
        s = frame(t, te, split, cat)
        for n, p in sets.items():
            s[f"pmf__{n}"] = list(np.round(p / p.sum(1, keepdims=True), 7))
        fr_t.append(g)
        fr_s.append(s)
    tot, st = pd.concat(fr_t, ignore_index=True), pd.concat(fr_s, ignore_index=True)
    crps = lambda d, n: M.pmf_scores(d.y.to_numpy(float), np.stack(d[f"pmf__{n}"].to_numpy()).astype(float))[0]
    slog = lambda d, n: -np.log(np.clip(np.stack(d[f"pmf__{n}"].to_numpy()).astype(float)[np.arange(len(d)), d.y.to_numpy(int)], 1e-12, 1))
    for eid, data, task, loss, ttl, names, b_n, p_n, eff, hyp in (
            (ids["tot"], tot, "count", crps, "total games: dynamic-anchored point chain vs best baseline", list(tot.filter(like="pmf__").columns),
             cfg3["totals_base"], "dyn_T", 0.03, ["TEN-H22"]),
            (ids["sets"], st, "count", slog, "set-score distribution (category index; use log score only): dynamic-anchored chain vs best baseline",
             list(st.filter(like="pmf__").columns), cfg3["sets_base"], "dyn_s", 0.005, ["TEN-H22"])):
        dd = data[data.split == "test"]
        cls = dd.event_time.dt.strftime("%Y-%m-%d").to_numpy()
        pn = [c[5:] for c in names]
        others = []
        for a, b in [(p_n, x) for x in pn if x != p_n]:
            r = M.paired_bootstrap(loss(dd, a) - loss(dd, b), cls)
            others.append(f"{a}-{b} {r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
        res.append(save_exp(eid, tour, ttl, task, data, b_n, p_n, pn, {n: n for n in pn}, eff, loss, hyp, t, cfg3,
                            "Completed standard matches. Secondary: " + "; ".join(others) + ".", n_var, sel))
    (DIR3 / f"test_summary_{tour}.json").write_text(json.dumps({"primaries": res, "calibration": cal}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--tour", choices=["atp", "wta"])
    a = ap.parse_args()
    path = DIR3 / "phase3_config.json"
    cfgs = json.loads(path.read_text()) if path.exists() else {}
    for tour in ([a.tour] if a.tour else ["atp", "wta"]):
        if a.stage == "val":
            val_stage(tour, cfgs)
            path.write_text(json.dumps(cfgs, indent=1))
        else:
            test_stage(tour, cfgs)


if __name__ == "__main__":
    main()
