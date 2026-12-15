"""Match experiments TEN-E01..E08.

  uv run python -m labs.tennis.experiments --stage val    # validation metrics only, nothing saved
  uv run python -m labs.tennis.experiments --stage test   # after the pre-registration: score test once and save
"""
import argparse
import warnings
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from apex import PROCESSED, ROOT, SEED, experiment, metrics as M
from labs.tennis import common as C
from labs.tennis.markov import match_dist

warnings.filterwarnings("ignore", category=FutureWarning)
DIR = PROCESSED / "tennis"
TOURS = {"atp": ("TEN-E01", "TEN-E03", "TEN-E05", "TEN-E07"), "wta": ("TEN-E02", "TEN-E04", "TEN-E06", "TEN-E08")}
LOGIT_C = (0.01, 0.1, 1.0)
GBM_GRID = [{"max_depth": d, "n_estimators": n} for d in (2, 3) for n in (250, 600)]


def logit_fit(X, y, c):
    sd = X.std(0)
    sd[sd == 0] = 1
    m = LogisticRegression(fit_intercept=False, C=c, max_iter=2000).fit(X / sd, y)
    return lambda Z: m.predict_proba(Z / sd)[:, 1]


def gbm_fit(X, y, params):
    m = XGBClassifier(**params, learning_rate=0.03, subsample=0.8, min_child_weight=20, reg_lambda=5.0,
                      n_jobs=2, random_state=SEED)
    m.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]))  # orientation-symmetric training set
    return lambda Z: (m.predict_proba(Z)[:, 1] + 1 - m.predict_proba(-Z)[:, 1]) / 2


def final_tb(level, season, bo):
    return 10 if level == "G" and season >= 2022 else 7


def markov_columns(t):
    """Serve/return Markov outputs per match."""
    out = [match_dist(round(a, 3), round(b, 3), bo, final_tb(lv, s, bo))
           for a, b, bo, lv, s in zip(t.spa, t.spb, t.best_of, t.level, t.season)]
    return out


class EloImplied:
    """Markov distributions whose match probability equals a given Elo probability at serve level mu."""
    DELTA = np.linspace(-0.2, 0.2, 81)

    def __init__(self):
        self.curve = {}

    def __call__(self, p, mu, bo, tb):
        mu = round(min(max(mu, 0.5), 0.74), 2)
        key = (mu, bo, tb)
        if key not in self.curve:
            self.curve[key] = np.array([match_dist(round(mu + x, 3), round(mu - x, 3), bo, tb)[0]
                                        for x in self.DELTA])
        x = float(np.interp(p, self.curve[key], self.DELTA))
        x = round(x, 3)
        return match_dist(round(mu + x, 3), round(mu - x, 3), bo, tb)


def tour_level(t):
    """Trailing (strictly earlier dates) mean serve-point probability by surface, from the state model."""
    lvl = (t.spa + t.spb) / 2
    daily = lvl.groupby([t.surface, t.event_time]).mean()
    trail = daily.groupby(level=0).transform(lambda s: s.shift(1).rolling(60, min_periods=1).mean())
    v = trail.reindex(pd.MultiIndex.from_arrays([t.surface, t.event_time])).to_numpy()
    return np.where(np.isfinite(v), v, 0.62)


def moments(pmf):
    k = np.arange(len(pmf))
    mu = float((k * pmf).sum())
    return mu, float(np.sqrt(((k - mu) ** 2 * pmf).sum()))


def discrete_scores(pmfs, y, seed=SEED):
    """Exact discrete CRPS and randomised-PIT coverage of the full predictive pmf."""
    rng = np.random.default_rng(seed)
    crps, pit = [], []
    for pmf, obs in zip(pmfs, y.astype(int)):
        obs = min(obs, len(pmf) - 1)
        cdf = np.cumsum(pmf)
        step = (np.arange(len(pmf)) >= obs).astype(float)
        crps.append(float(((cdf - step) ** 2).sum()))
        below = cdf[obs - 1] if obs > 0 else 0.0
        pit.append(below + rng.random() * pmf[obs])
    pit = np.array(pit)
    return {"crps_discrete": float(np.mean(crps)),
            **{f"coverage{int(100 * c)}": float(np.mean(np.abs(pit - 0.5) <= c / 2)) for c in (0.5, 0.8, 0.95)}}


def predict_split(t, split, hyper):
    """Fit on everything before `split` (from 2005) and predict it."""
    first = C.SPLIT_YEARS[split][0]
    tr = t[(t.season >= 2005) & (t.season < first)]
    te = t[t.season.isin(C.SPLIT_YEARS[split])]
    y = tr.y.to_numpy()
    p = {}

    def logit_on(cols, c):
        return logit_fit(tr[cols].to_numpy(float), y, c)(te[cols].to_numpy(float))

    p["rank"] = logit_on(["rank"], 1.0)
    for name, col in (("elo", "elo_overall"), ("surface_elo", "elo_surface"), ("blend_elo", "elo_blend")):
        p[name] = (1 / (1 + 10 ** (-te[col] / 400))).to_numpy()
    p["logit"] = logit_on(C.FEATURES, hyper["logit_c"])
    p["gbm"] = gbm_fit(tr[C.FEATURES].to_numpy(float), y, hyper["gbm"])(te[C.FEATURES].to_numpy(float))
    p["logit_core"] = logit_on(["elo", "elo_bo5"], hyper["logit_c"])
    for g, cols in C.FEATURE_GROUPS.items():
        keep = [f for f in C.FEATURES if f not in cols]
        p[f"logit_no_{g}"] = logit_on(keep, hyper["logit_c"])
        p[f"gbm_no_{g}"] = gbm_fit(tr[keep].to_numpy(float), y, hyper["gbm"])(te[keep].to_numpy(float))
    # Markov
    p["markov"] = np.array([m[0] for m in markov_columns(te)])
    ptr = np.array([m[0] for m in markov_columns(tr)])

    def logit_p(q):
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return np.log(q / (1 - q))[:, None]

    p["markov_recal"] = logit_fit(logit_p(ptr), y, 100.0)(logit_p(p["markov"]))
    return te, p


def totals_split(t, split):
    """Total-games and deciding-set distributions, completed standard-format matches only."""
    first = C.SPLIT_YEARS[split][0]
    ok = t.completed & t.standard
    tr = t[ok & (t.season >= 2005) & (t.season < first)]
    te = t[ok & t.season.isin(C.SPLIT_YEARS[split])]
    emp = {}
    for (surf, bo), g in tr.groupby(["surface", "best_of"]):
        pmf = np.bincount(g.games.clip(upper=13 * bo), minlength=13 * bo + 1).astype(float)
        emp[(surf, bo)] = (pmf / pmf.sum(), float((g.sets == bo).mean()))
    for bo, g in tr.groupby("best_of"):
        pmf = np.bincount(g.games.clip(upper=13 * bo), minlength=13 * bo + 1).astype(float)
        emp[("any", bo)] = (pmf / pmf.sum(), float((g.sets == bo).mean()))
    level = pd.Series(tour_level(t), index=t.index).loc[te.index]
    implied = EloImplied()
    models = {"empirical": [], "markov_sr": [], "markov_elo": [], "markov_hybrid": []}
    for r, lv in zip(te.itertuples(), level):
        tb = final_tb(r.level, r.season, r.best_of)
        e = emp.get((r.surface, r.best_of), emp[("any", r.best_of)])
        models["empirical"].append((e[1], e[0]))
        sr = match_dist(round(r.spa, 3), round(r.spb, 3), r.best_of, tb)
        models["markov_sr"].append((sr[1], sr[2]))
        pel = 1 / (1 + 10 ** (-r.elo_blend / 400))
        for name, mu in (("markov_elo", lv), ("markov_hybrid", (r.spa + r.spb) / 2)):
            x = implied(pel, mu, r.best_of, tb)
            models[name].append((x[1], x[2]))
    return te, models


def base_frame(te, split, y):
    out = te[["event_id", "event_time", "season"]].copy()
    out["split"] = split
    out["y"] = np.asarray(y, float)
    out["group__surface"] = te.surface.to_numpy()
    out["group__best_of"] = te.best_of.to_numpy()
    out["group__level"] = te.level.to_numpy()
    return out


def select(t):
    """Hyper-parameters chosen on validation log loss only."""
    tr = t[(t.season >= 2005) & (t.season <= 2020)]
    va = t[t.season.isin(C.SPLIT_YEARS["val"])]
    X, Z = tr[C.FEATURES].to_numpy(float), va[C.FEATURES].to_numpy(float)
    y, yv = tr.y.to_numpy(), va.y.to_numpy()
    c = min(LOGIT_C, key=lambda c: M.log_loss(yv, logit_fit(X, y, c)(Z)))
    g = min(GBM_GRID, key=lambda g: M.log_loss(yv, gbm_fit(X, y, g)(Z)))
    return {"logit_c": c, "gbm": g}


DESC = {
    "rank": ("Logistic regression on log ranking ratio", 1),
    "elo": ("Overall Elo, K=k0/(n+5)^0.4", 2), "surface_elo": ("Surface-only Elo", 2),
    "blend_elo": ("Weighted overall + surface Elo (weight chosen on val)", 3),
    "logit": ("Symmetric logistic regression on all pre-match feature groups", len(C.FEATURES)),
    "gbm": ("Orientation-symmetrised XGBoost on all features", 100),
    "logit_core": ("Logistic regression on Elo and Elo x best-of-5 only", 2),
    "markov": ("Point-level Markov chain from shrunk opponent-adjusted serve/return rates", 5),
    "markov_recal": ("Markov probability with a fitted logit slope", 6),
    "empirical": ("Historical frequency by surface and best-of", 1),
    "markov_sr": ("Markov chain driven by the serve/return model", 5),
    "markov_elo": ("Markov chain at tour serve level, skill gap solved from blended Elo", 4),
    "markov_hybrid": ("Markov chain at serve/return level, skill gap solved from blended Elo", 6),
}

SOURCES = [
    "stats.tennismylife.org ATP and WTA match CSVs 2000-2026 (TennisMyLife; personal/educational/"
    "non-commercial research only, no commercial use)",
    "Integrity cross-check: Aneeshers/tennis-sackmann-archive mirror (CC BY-NC-SA 4.0, Jeff Sackmann)",
]


def dataset_block(t, preds, params):
    tr = t[(t.season >= 2005) & (t.season <= 2020)]
    return {"sources": SOURCES, "n_train": int(len(tr)), "n_val": int((preds.split == "val").sum()),
            "n_test": int((preds.split == "test").sum()), "train_period": "2005-2020 (ratings warm-up from 2000)",
            "val_period": "2021-2023", "test_period": f"2024-01 to {t.event_time.max():%Y-%m-%d}",
            "tuned": params}


WEAK_COMMON = [
    "Source gives tournament start dates only: rest and load are coarse, and schedules of concurrent events "
    "are ordered by round, not by clock time.",
    "No injury, withdrawal-risk, weather, ball or altitude information; qualifying and lower-tier matches "
    "excluded, so newcomers are poorly rated.",
    "Third-party compiled data; cross-checked against a Sackmann mirror but not against official records.",
    "Test-fold ML and calibration fits use 2005-2023; hyper-parameters were chosen on 2021-2023.",
]


def meta(eid, tour, title, hyps, task, models, base, prim, dataset, interp, weak, status, ablations=None):
    m = {"id": eid, "agent": "tennis", "sport": "tennis", "title": f"{tour.upper()} {title}",
         "hypothesis_ids": hyps, "task": task, "dataset": dataset, "baseline": base, "primary": prim,
         "models": {n: {"description": DESC.get(n.split("_no_")[0] if "_no_" not in n else n, ("Ablation", 0))[0]
                        if "_no_" not in n else f"{n.split('_no_')[0]} without the {n.split('_no_')[1]} group",
                        "params": {}, "complexity": DESC.get(n, ("", len(C.FEATURES) - 1))[1]} for n in models},
         "status": status, "interpretation": interp, "weaknesses": weak,
         "next_action": "Independent audit; add qualifying/Challenger history and match-day timestamps.",
         "run_command": "uv run python -m labs.tennis.download && uv run python -m labs.tennis.pipeline && "
                        "uv run python -m labs.tennis.experiments --stage test"}
    if ablations:
        m["ablations"] = ablations
    return m


def verdict(y, pb, pp, times, min_effect):
    """Status and sentence computed from the pre-registered rule."""
    b = M.paired_bootstrap(M.log_loss_each(y, pp) - M.log_loss_each(y, pb),
                           pd.to_datetime(times).dt.strftime("%Y-%m-%d").to_numpy())
    if b["ci95"][1] < 0 and -b["mean"] >= min_effect:
        return "Preliminary", b
    if b["ci95"][0] > 0 or -b["ci95"][0] < min_effect:
        return "Rejected", b
    return "Inconclusive", b


def sentence(b, prim, base, unit):
    return (f"Test {unit} difference {prim} minus {base}: {b['mean']:+.4f} "
            f"(95% date-clustered CI {b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f}).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    stage = ap.parse_args().stage
    extra = {}
    for tour, (e_win, e_mk, e_tot, e_set) in TOURS.items():
        t = pd.read_parquet(DIR / f"{tour}_features.parquet")
        params = json.loads((DIR / f"{tour}_params.json").read_text())
        hyper = select(t)
        params["ml"] = hyper
        splits = ["val"] if stage == "val" else ["val", "test"]
        win, tot, sets = [], [], []
        dist = {}
        for split in splits:
            te, p = predict_split(t, split, hyper)
            f = base_frame(te, split, te.y)
            for k, v in p.items():
                f[f"p__{k}"] = np.clip(v, 1e-6, 1 - 1e-6)
            win.append(f)
            tt, models = totals_split(t, split)
            g = base_frame(tt, split, tt.games)
            s = base_frame(tt, split, (tt.sets == tt.best_of))
            dist[split] = {}
            for name, preds in models.items():
                mom = [moments(pmf) for _, pmf in preds]
                g[f"mu__{name}"] = [a for a, _ in mom]
                g[f"sigma__{name}"] = [b for _, b in mom]
                s[f"p__{name}"] = np.clip([d for d, _ in preds], 1e-6, 1 - 1e-6)
                dist[split][name] = discrete_scores([pmf for _, pmf in preds], tt.games.to_numpy())
            tot.append(g)
            sets.append(s)
        win, tot, sets = (pd.concat(x, ignore_index=True) for x in (win, tot, sets))
        extra[tour] = dist
        if stage == "val":
            y = win.y.to_numpy()
            print(f"== {tour} hyper {hyper}")
            for c in [c for c in win.columns if c.startswith("p__")]:
                print(f"  {c:28s} ll={M.log_loss(y, win[c].to_numpy()):.4f} brier={M.brier(y, win[c].to_numpy()):.4f}")
            for n, v in dist["val"].items():
                sll = M.log_loss(sets.y.to_numpy(), sets[f"p__{n}"].to_numpy())
                print(f"  totals {n:14s} {v} decider_ll={sll:.4f}")
            continue

        def te_(f):
            return f[f.split == "test"]

        # E-win
        w = te_(win)
        y = w.y.to_numpy()
        st, b = verdict(y, w.p__elo.to_numpy(), w.p__logit.to_numpy(), w.event_time, 0.003)
        abl = [{"removed": g, "model": f"{m}_no_{g}", "note": f"leave-one-group-out from {m}"}
               for g in C.FEATURE_GROUPS for m in ("logit", "gbm")]
        experiment.save(meta(e_win, tour, "match win probability", [f"TEN-H{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 13, 14)],
                             "binary", [c[3:] for c in [c for c in win.columns if c.startswith("p__")] if not c[3:].startswith("markov")],
                             "elo", "logit", dataset_block(t, win, params), sentence(b, "logit", "elo", "log-loss"),
                             WEAK_COMMON, st, abl),
                        win.drop(columns=["p__markov", "p__markov_recal"]))
        # Markov match probability
        st, b = verdict(y, w.p__blend_elo.to_numpy(), w.p__markov.to_numpy(), w.event_time, 0.003)
        experiment.save(meta(e_mk, tour, "Markov serve/return model vs blended Elo (match winner)", ["TEN-H09"],
                             "binary", ["blend_elo", "markov", "markov_recal"], "blend_elo", "markov",
                             dataset_block(t, win, params), sentence(b, "markov", "blend_elo", "log-loss"),
                             WEAK_COMMON + ["iid points and a single serve probability per player per match."], st),
                        win[[c for c in win.columns if not c.startswith("p__")]
                            + ["p__blend_elo", "p__markov", "p__markov_recal"]])
        # totals
        g = te_(tot)
        clusters = g.event_time.dt.strftime("%Y-%m-%d").to_numpy()
        cr = {n: M.crps_gaussian_each(g.y.to_numpy(), g[f"mu__{n}"].to_numpy(), g[f"sigma__{n}"].to_numpy())
              for n in dist["test"]}
        b = M.paired_bootstrap(cr["markov_sr"] - cr["empirical"], clusters)
        st = ("Preliminary" if b["ci95"][1] < 0 and -b["mean"] >= 0.05 else
              "Rejected" if b["ci95"][0] > 0 or -b["ci95"][0] < 0.05 else "Inconclusive")
        d = dist["test"]
        txt = sentence(b, "markov_sr", "empirical", "Gaussian CRPS (games)") + " Exact discrete CRPS / 80% coverage: " + \
            "; ".join(f"{n} {v['crps_discrete']:.3f} / {v['coverage80']:.3f}" for n, v in d.items()) + "."
        experiment.save(meta(e_tot, tour, "total games distribution", ["TEN-H10"], "continuous", list(d), "empirical",
                             "markov_sr", dataset_block(t, tot, params), txt,
                             WEAK_COMMON + ["Scored only on completed standard-format matches (conditions on no "
                                            "retirement).", "Gaussian CRPS approximates a multimodal discrete "
                                            "distribution; discrete scores are in the interpretation."], st), tot)
        s = te_(sets)
        st, b = verdict(s.y.to_numpy(), s.p__empirical.to_numpy(), s.p__markov_sr.to_numpy(), s.event_time, 0.003)
        experiment.save(meta(e_set, tour, "probability of a deciding set", ["TEN-H10"], "binary", list(d),
                             "empirical", "markov_sr", dataset_block(t, sets, params),
                             sentence(b, "markov_sr", "empirical", "log-loss"),
                             WEAK_COMMON + ["Completed standard-format matches only."], st), sets)
    if stage == "test":
        (ROOT / "labs" / "tennis" / "results_distribution.json").write_text(json.dumps(extra, indent=1))
        print(json.dumps(extra, indent=1))


if __name__ == "__main__":
    main()
