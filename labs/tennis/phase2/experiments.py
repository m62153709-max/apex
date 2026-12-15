"""TEN-E11..E16.

  uv run python -m labs.tennis.phase2.experiments --stage val    # tune; validation metrics only
  uv run python -m labs.tennis.phase2.experiments --stage test   # after the pre-registration: score test and save
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from apex import experiment, metrics as M
from labs.tennis import common as C
from labs.tennis.phase2 import model as P

DIR = P.DIR
CFG = DIR / "phase2_config.json"
IDS = {"atp": ("TEN-E11", "TEN-E13", "TEN-E15"), "wta": ("TEN-E12", "TEN-E14", "TEN-E16")}
ELO_GRID = list(itertools.product((150, 250, 350), (0.0, 0.5, 1.0), (1.0, 0.85), (1.0, 1.5)))
SCALES = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ELO_COLS = ["m_elo", "m_surf", "m_elo_bo5"]
PLUS_COLS = ELO_COLS + ["rank", "points", "age", "age_curve"]
STRONG_COLS = C.FEATURES + ELO_COLS
SS_COLS = STRONG_COLS + ["ss_logit", "ss_logit_sd"]


def lfit(X, y, c):
    sd = X.std(0)
    sd[sd == 0] = 1
    m = LogisticRegression(fit_intercept=False, C=c, max_iter=3000).fit(X / sd, y)
    return lambda Z: np.clip(m.predict_proba(Z / sd)[:, 1], 1e-6, 1 - 1e-6)


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def masks(t):
    s = t.season
    return ((s >= 2005) & (s <= 2020)).to_numpy(), s.isin(C.SPLIT_YEARS["val"]).to_numpy(), \
        s.isin(C.SPLIT_YEARS["test"]).to_numpy()


def add_elo(t, d, params):
    r, state = P.run_elo(d, params)
    t["m_elo"], t["m_surf"] = r[:, 0], r[:, 1]
    t["m_elo_bo5"] = r[:, 0] * (t.best_of == 5)
    return state


def fit_predict(t, cols, first_season, c=10.0):
    """Logistic fit on 2005..first_season-1, predictions for every row."""
    tr = ((t.season >= 2005) & (t.season < first_season)).to_numpy()
    X = t[cols].to_numpy(float)
    return lfit(X[tr], t.y.to_numpy()[tr], c)(X)


def prepare(tour, cfg=None, data=None):
    """Feature table with Phase I features, margin Elo and state-space predictions; tunes if cfg is None."""
    if data is None:
        t, d = pd.read_parquet(DIR / f"{tour}_features.parquet"), P.matches(tour)
    else:  # prospective: (features, matches) including not-yet-played rows at the end
        t, d = data
        t = t.copy()
    assert len(t) == len(d)
    a_first = (d.w < d.l).to_numpy()
    assert (t.y.to_numpy() == a_first).all() and (t.event_time.to_numpy() == d.date.to_numpy()).all()
    rows = P.ss_rows(d)
    tune = cfg is None
    cfg = cfg or {}
    T = P.tables()
    key = P.key_index(t.best_of, t.level, t.season)
    tr, va, _ = masks(t)
    y = t.y.to_numpy(float)
    if tune:
        best = None
        for c, mov, idle, sm in ELO_GRID:
            params = {"c": c, "mov": mov, "idle": idle, "smult": sm}
            add_elo(t, d, params)
            ll = M.log_loss(y[va], fit_predict(t, ELO_COLS, 2021)[va])
            if best is None or ll < best[0]:
                best = (ll, params)
        cfg["elo"] = best[1]
        cfg["ss"], cfg["ss_val_loglik"] = P.tune_ss(rows)
    elo_state = add_elo(t, d, cfg["elo"])
    pred, ss_state = P.run_ss(rows, cfg["ss"])
    export_pred, _ = P.run_ss(rows, cfg["ss"], court=False)
    if tune:  # quadrature variance scales, validation only
        yw = y[va]
        cfg["c_win"] = min(SCALES, key=lambda s: M.log_loss(yw, np.clip(
            P.match_prob(T, key[va], pred[va], s, 0.25), 1e-6, 1 - 1e-6)))
        ok = va & (t.completed & t.standard).to_numpy()
        g = np.minimum(t.games.to_numpy()[ok].astype(int), P.K - 1)
        scores = {}
        for cg, cl in itertools.product(SCALES, SCALES):
            pmf = P.distributions(T, key[ok], pred[ok], cg, cl)[2]
            scores[(cg, cl)] = float(-np.log(np.maximum(pmf[np.arange(len(g)), g], 1e-12)).mean())
        cfg["c_gap"], cfg["c_level"] = min(scores, key=scores.get)
    ss_p = np.clip(P.match_prob(T, key, pred, cfg["c_win"], 0.25), 1e-6, 1 - 1e-6)
    t["ss_p"] = ss_p
    t["ss_logit"] = lo(ss_p)
    t["ss_logit_sd"] = lo(ss_p) * np.sqrt(pred[:, 2] + pred[:, 3])
    return t, {"d": d, "pred": pred, "export_pred": export_pred, "key": key, "T": T, "elo": elo_state,
               "ss": ss_state, "cfg": cfg}


# ------------------------------------------------------------------ match winner
def win_models(t, ctx, first_season):
    cfg = ctx["cfg"]
    p = {"strong_elo": fit_predict(t, ELO_COLS, first_season),
         "elo_plus": fit_predict(t, PLUS_COLS, first_season),
         "logit_p1": fit_predict(t, C.FEATURES, first_season, cfg["c_p1"]),
         "logit_strong": fit_predict(t, STRONG_COLS, first_season, cfg["c_strong"]),
         "logit_ss": fit_predict(t, SS_COLS, first_season, cfg["c_ss"]),
         "ss_point": t.ss_p.to_numpy(),
         "ss_nounc": np.clip(P.match_prob(ctx["T"], ctx["key"], ctx["pred"], 0, 0, 1), 1e-6, 1 - 1e-6)}
    return p


def tune_logit(t):
    _, va, _ = masks(t)
    y = t.y.to_numpy(float)[va]
    return {name: min((0.01, 0.1, 1.0), key=lambda c: M.log_loss(y, fit_predict(t, cols, 2021, c)[va]))
            for name, cols in (("c_p1", C.FEATURES), ("c_strong", STRONG_COLS), ("c_ss", SS_COLS))}


# ------------------------------------------------------------------ totals
def gpmf(g, bo):
    return np.bincount(np.minimum(g, P.K - 1), minlength=P.K).astype(float)


def elo_cond(t, p_strong, fit, pred_mask, nbins, shrink):
    """Historical games pmf / deciding rate by surface x best-of x closeness of the strong-Elo forecast."""
    close = np.abs(p_strong - 0.5)
    f = t[fit]
    edges = np.quantile(close[fit], np.linspace(0, 1, nbins + 1)[1:-1])
    bins = np.searchsorted(edges, close)
    games = f.games.to_numpy().astype(int)
    dec = (f.sets == f.best_of).to_numpy(float)
    b_f, bo_f, s_f = bins[fit], f.best_of.to_numpy(), f.surface.to_numpy()
    cache, out_pmf, out_dec = {}, [], []
    for b, bo, s in zip(bins[pred_mask], t.best_of.to_numpy()[pred_mask], t.surface.to_numpy()[pred_mask]):
        if (b, bo, s) not in cache:
            par = (b_f == b) & (bo_f == bo)
            cell = par & (s_f == s)
            base = gpmf(games[par], bo)
            base /= base.sum()
            pmf = (gpmf(games[cell], bo) + shrink * base) / (cell.sum() + shrink)
            cache[(b, bo, s)] = (pmf, (dec[cell].sum() + shrink * dec[par].mean()) / (cell.sum() + shrink))
        out_pmf.append(cache[(b, bo, s)][0])
        out_dec.append(cache[(b, bo, s)][1])
    return np.array(out_dec), np.array(out_pmf)


def empirical(t, fit, pred_mask):
    return elo_cond(t, np.full(len(t), 0.5), fit, pred_mask, 1, 50.0)


def smooth(pmf):
    """Tiny uniform mass over the possible range so that log scores are finite for every model."""
    u = np.zeros(P.K)
    u[12:66] = 1 / 54
    return (1 - 1e-4) * pmf + 1e-4 * u


def totals_models(t, ctx, split, anchor, p_strong):
    cfg, T, key, pred = ctx["cfg"], ctx["T"], ctx["key"], ctx["pred"]
    ok = (t.completed & t.standard).to_numpy()
    first = C.SPLIT_YEARS[split][0]
    fit = ok & ((t.season >= 2005) & (t.season < first)).to_numpy()
    te = ok & t.season.isin(C.SPLIT_YEARS[split]).to_numpy()
    out = {"empirical": empirical(t, fit, te),
           "elo_cond": elo_cond(t, p_strong, fit, te, cfg["nbins"], cfg["shrink"])}
    for name, pr, cg, cl, order in (("ss_nounc", pred, 0, 0, 1), ("ss_unc", pred, cfg["c_gap"], cfg["c_level"], 7)):
        out[name] = P.distributions(T, key[te], pr[te], cg, cl, order)[1:]
    shift = P.anchor_shift(T, key[te], pred[te], anchor[te], cfg["c_gap"], cfg["c_level"])
    out["ss_anchored"] = P.distributions(T, key[te], pred[te], cfg["c_gap"], cfg["c_level"], 7, shift)[1:]
    w = cfg.get("w_blend", 0.5)
    out["ss_blend"] = tuple(w * a + (1 - w) * b for a, b in zip(out["ss_anchored"], out["elo_cond"]))
    out = {n: (np.clip(a, 1e-6, 1 - 1e-6), smooth(b)) for n, (a, b) in out.items()}
    return te, out


def games_scores(pmf, g):
    crps, logs, _, cover = M.pmf_scores(g, pmf)
    return {"crps": float(crps.mean()), "log_score": float(logs.mean()),
            **{f"cov{k}": float(v.mean()) for k, v in cover.items()}}


def tune_totals(t, ctx, win):
    cfg = ctx["cfg"]
    _, va, _ = masks(t)
    ok = (t.completed & t.standard).to_numpy()
    fit, te = ok & (t.season >= 2005).to_numpy() & (t.season <= 2020).to_numpy(), ok & va
    g = t.games.to_numpy()[te].astype(int)
    crps = lambda pmf: float(M.pmf_scores(g, smooth(pmf))[0].mean())
    cfg["nbins"], cfg["shrink"] = min(itertools.product((2, 4, 6, 10), (20.0, 100.0, 400.0)),
                                      key=lambda x: crps(elo_cond(t, win["strong_elo"], fit, te, *x)[1]))
    cfg["w_blend"] = 0.5
    _, out = totals_models(t, ctx, "val", win["logit_ss"], win["strong_elo"])
    a, b = out["ss_anchored"][1], out["elo_cond"][1]
    cfg["w_blend"] = min((0.0, 0.25, 0.5, 0.75, 1.0), key=lambda w: crps(w * a + (1 - w) * b))


# ------------------------------------------------------------------ save
DESC = {
    "strong_elo": ("Games-margin-aware overall+surface Elo with idle regression, logistic-calibrated", 3),
    "elo_plus": ("Strong Elo plus rank, points and age", 7),
    "logit_p1": ("Phase I logistic (all pre-match features)", len(C.FEATURES)),
    "logit_strong": ("Phase I logistic features plus margin Elo", len(STRONG_COLS)),
    "logit_ss": ("logit_strong plus state-space serve/return probability and its uncertainty interaction",
                 len(SS_COLS)),
    "ss_point": ("State-space serve/return with uncertainty, point-to-match chain", 8),
    "ss_nounc": ("State-space posterior means, no uncertainty integration", 6),
    "empirical": ("Historical frequency by surface and best-of", 1),
    "elo_cond": ("Historical frequency by surface, best-of and strong-Elo closeness, shrunk", 5),
    "ss_unc": ("Point-to-match chain integrated over serve-skill and match-day uncertainty", 8),
    "ss_anchored": ("ss_unc with serve gap shifted to match the logit_ss win probability", 40),
    "ss_blend": ("Weighted ss_anchored and elo_cond (weight from validation)", 45),
}

SOURCES = ["stats.tennismylife.org ATP and WTA match CSVs 2000-2026 (TennisMyLife; non-commercial research only)"]

WEAK = ["The 2024-2026 test block was already seen in Phase I and by the audit; no fresh holdout exists. "
        "Only prospective results would be clean.",
        "The design (uncertainty, anchoring) was motivated by Phase I test failures (TEN-E03..E08, MATH-E22/E23).",
        "Tournament start dates only; no injuries, withdrawals, weather; no qualifying/Challenger history.",
        "Diagonal Kalman approximation; hyper-parameters and variance scales chosen on 2021-2023."]


def frame(t, mask, split, y):
    f = t.loc[mask, ["event_id", "event_time", "season"]].copy()
    f["split"] = split
    f["y"] = np.asarray(y, float)
    f["group__surface"] = t.surface.to_numpy()[mask]
    f["group__best_of"] = t.best_of.to_numpy()[mask]
    return f


def save(eid, tour, title, task, preds, base, prim, names, min_effect, loss, hyps, t, cfg, extra_text):
    d = preds[preds.split == "test"]
    b = M.paired_bootstrap(loss(d, prim) - loss(d, base),
                           pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy())
    status = ("Preliminary" if b["ci95"][1] < 0 and -b["mean"] >= min_effect else
              "Rejected" if b["ci95"][0] > 0 or -b["ci95"][0] < min_effect else "Inconclusive")
    txt = (f"Test {'CRPS (games)' if task == 'count' else 'log loss'} difference {prim} minus {base}: "
           f"{b['mean']:+.4f} (95% date-clustered CI {b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f}); "
           f"minimum meaningful effect {min_effect}. {extra_text}")
    experiment.save({
        "id": eid, "agent": "tennis", "sport": "tennis", "phase": 2, "title": f"{tour.upper()} {title}",
        "hypothesis_ids": hyps, "task": task, "baseline": base, "primary": prim,
        "models": {n: {"description": DESC[n][0], "params": cfg, "complexity": DESC[n][1]} for n in names},
        "dataset": {"sources": SOURCES, "n_train": int(masks(t)[0].sum()), "n_val": int((preds.split == "val").sum()),
                    "n_test": int(len(d)), "train_period": "2005-2020 (ratings warm-up from 2000)",
                    "val_period": "2021-2023", "test_period": f"2024-01 to {t.event_time.max():%Y-%m-%d}"},
        "status": status, "interpretation": txt, "weaknesses": WEAK,
        "next_action": "Independent audit; prospective scoring from January 2027.",
        "run_command": "uv run python -m labs.tennis.pipeline && uv run python -m labs.tennis.phase2.experiments "
                       "--stage val && uv run python -m labs.tennis.phase2.experiments --stage test",
    }, preds)
    print(eid, status, txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    stage = ap.parse_args().stage
    cfgs = json.loads(CFG.read_text()) if stage == "test" else {}
    for tour, (e_win, e_tot, e_set) in IDS.items():
        t, ctx = prepare(tour, cfgs.get(tour))
        cfg = ctx["cfg"]
        _, va, te_mask = masks(t)
        if stage == "val":
            cfg.update(tune_logit(t))
        wv = win_models(t, ctx, 2021)
        if stage == "val":
            tune_totals(t, ctx, wv)
            y = t.y.to_numpy(float)[va]
            print(f"== {tour} cfg {cfg}")
            for n, p in wv.items():
                print(f"  win {n:14s} val log loss {M.log_loss(y, p[va]):.4f}")
            ok, out = totals_models(t, ctx, "val", wv["logit_ss"], wv["strong_elo"])
            g = t.games.to_numpy()[ok].astype(int)
            dec = (t.sets == t.best_of).to_numpy(float)[ok]
            scores = {}
            for n, (pdc, pmf) in out.items():
                scores[n] = games_scores(pmf, g)
                print(f"  games {n:12s}", {k: round(v, 4) for k, v in scores[n].items()},
                      "decider_ll", round(M.log_loss(dec, pdc), 4))
            cfg["totals_primary"] = min(("ss_nounc", "ss_unc", "ss_anchored", "ss_blend"),
                                        key=lambda n: scores[n]["crps"])
            # export gate: posterior means without court effect vs Phase I point estimates, validation only
            T, key = ctx["T"], ctx["key"]
            eta = np.column_stack(
                [lo(t.spa.to_numpy()), lo(t.spb.to_numpy()), *(np.full(len(t), 1e-9),) * 2, np.zeros(len(t))])
            gate = {}
            for n, pr in (("p1_point", eta), ("ss_export", ctx["export_pred"])):
                pm = P.match_prob(T, key[va], pr[va], 0, 0, 1)
                pmf = P.distributions(T, key[ok], pr[ok], 0, 0, 1)[2]
                gate[n] = {"win_ll": M.log_loss(t.y.to_numpy(float)[va], np.clip(pm, 1e-6, 1 - 1e-6)),
                           "games_crps": games_scores(smooth(pmf), g)["crps"]}
            cfg["export_gate"] = gate
            print("  export gate", gate, "primary totals:", cfg["totals_primary"])
            cfgs[tour] = cfg
            continue

        # ---- test ----
        frames, tot, sets = [], [], []
        for split, mask, first in (("val", va, 2021), ("test", te_mask, 2024)):
            w = wv if split == "val" else win_models(t, ctx, 2024)
            f = frame(t, mask, split, t.y.to_numpy()[mask])
            for n, p in w.items():
                f[f"p__{n}"] = p[mask]
            frames.append(f)
            ok, out = totals_models(t, ctx, split, w["logit_ss"], w["strong_elo"])
            g = frame(t, ok, split, t.games.to_numpy()[ok])
            s = frame(t, ok, split, (t.sets == t.best_of).to_numpy()[ok])
            for n, (pdc, pmf) in out.items():
                g[f"pmf__{n}"] = list(np.round(pmf / pmf.sum(1, keepdims=True), 7))
                s[f"p__{n}"] = pdc
            tot.append(g)
            sets.append(s)
        win, tot, sets = (pd.concat(x, ignore_index=True) for x in (frames, tot, sets))
        ll = lambda d, n: M.log_loss_each(d.y.to_numpy(float), d[f"p__{n}"].to_numpy(float))
        crps = lambda d, n: M.pmf_scores(d.y.to_numpy(float), np.stack(d[f"pmf__{n}"].to_numpy()).astype(float))[0]
        dt = win[win.split == "test"]
        others = []
        for a, b in (("logit_ss", "strong_elo"), ("logit_ss", "logit_p1"), ("ss_point", "strong_elo"),
                     ("ss_point", "ss_nounc"), ("logit_strong", "logit_p1")):
            r = M.paired_bootstrap(ll(dt, a) - ll(dt, b), dt.event_time.dt.strftime("%Y-%m-%d").to_numpy())
            others.append(f"{a}-{b} {r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
        save(e_win, tour, "match winner: dynamic serve/return state added to the strong logistic", "binary", win,
             "logit_strong", "logit_ss", list(w), 0.002, ll, ["TEN-H16", "TEN-H17"], t, cfg,
             "Secondary: " + "; ".join(others) + ".")
        prim = cfg["totals_primary"]
        for eid, data, task, loss, title, eff, hyp in (
                (e_tot, tot, "count", crps, "total games distribution: point-level model vs Elo-conditional history",
                 0.03, ["TEN-H18", "TEN-H19"]),
                (e_set, sets, "binary", ll, "deciding set: point-level model vs Elo-conditional history", 0.003,
                 ["TEN-H18"])):
            dd = data[data.split == "test"]
            others = []
            for a, b in ((prim, "empirical"), ("ss_unc", "ss_nounc"), ("ss_unc", "elo_cond"),
                         ("ss_anchored", "elo_cond")):
                r = M.paired_bootstrap(loss(dd, a) - loss(dd, b), dd.event_time.dt.strftime("%Y-%m-%d").to_numpy())
                others.append(f"{a}-{b} {r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
            save(eid, tour, title, task, data, "elo_cond", prim, list(out), eff, loss, hyp, t, cfg,
                 "Completed standard-format matches only. Secondary: " + "; ".join(others) + ".")
    if stage == "val":
        CFG.write_text(json.dumps(cfgs, indent=1))


if __name__ == "__main__":
    main()
