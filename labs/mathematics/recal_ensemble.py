"""MATH-E01..E15: post-hoc recalibration and ensembling of lab win models (fit on val, score on test)."""
import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from apex import experiment
from labs.mathematics.common import logit, sig, save, md

RECAL = ["BB-E01", "BB-E06", "BB-E08", "NFL-E02", "MLB-E01", "TEN-E01", "TEN-E02", "INT-E01", "INT-E03"]
POOLS = {
    "nba": ("BB-E01", {"BB-E01": ["record", "eff_ratings", "logit_ratings", "logit_full", "gbm_full", "elo_mov", "elo_wl"]}),
    "ncaam": ("BB-E06", {"BB-E06": ["record", "eff_ratings", "logit_ratings", "elo_mov", "elo_wl", "logit_full", "gbm_full"]}),
    "nfl": ("NFL-E02", {"NFL-E01": ["record", "elo", "epa"], "NFL-E02": ["logit_full"], "NFL-E03": ["gbm"],
                        "NFL-E04": ["elo_qb"]}),
    "mlb": ("MLB-E01", {"MLB-E01": ["elo", "prev_record", "std_record", "elo_sp", "logit_full", "gbm_full"]}),
    "atp": ("TEN-E01", {"TEN-E01": ["rank", "elo", "surface_elo", "blend_elo", "logit", "gbm", "logit_core"],
                        "TEN-E03": ["markov"]}),
    "wta": ("TEN-E02", {"TEN-E02": ["rank", "elo", "surface_elo", "blend_elo", "logit", "gbm", "logit_core"],
                        "TEN-E04": ["markov"]}),
}
WEAK = ("Calibrator/weights fitted on the lab's validation block, which the lab also used for model selection; "
        "where labs refit base models on a longer window for test, the val-fitted map is applied to a shifted model. "
        "Test blocks were already scored by the source labs. No multiplicity correction.")


def platt(pv, yv, pt, intercept=True):
    m = LogisticRegression(C=1e8, fit_intercept=intercept, max_iter=10000).fit(logit(pv)[:, None], yv)
    return m.predict_proba(logit(pt)[:, None])[:, 1], {"a": float(np.ravel(m.intercept_)[0]), "b": float(m.coef_[0, 0])}


def isotonic(pv, yv, pt, mirror):
    if mirror:
        pv, yv = np.r_[pv, 1 - pv], np.r_[yv, 1 - yv]
    m = IsotonicRegression(out_of_bounds="clip").fit(pv, yv)
    q = m.predict(pt)
    if mirror:
        q = (q + 1 - m.predict(1 - pt)) / 2
    return q


def beta(pv, yv, pt):
    X = lambda p: np.column_stack([np.log(np.clip(p, 1e-6, 1)), -np.log(np.clip(1 - p, 1e-6, 1))])
    m = LogisticRegression(C=1e8, max_iter=10000).fit(X(pv), yv)
    return m.predict_proba(X(pt))[:, 1], {"a": float(m.coef_[0, 0]), "b": float(m.coef_[0, 1]), "c": float(m.intercept_[0])}


def recalibration():
    for i, src in enumerate(RECAL, 1):
        meta, df = experiment.load(src)
        ten = meta["sport"] == "tennis"
        prim = meta["primary"]
        p, y = df[f"p__{prim}"].to_numpy(float), df.y.to_numpy(float)
        v = (df.split == "val").to_numpy()
        out = df[["event_id", "event_time", "season", "split", "y"]].copy()
        out["p__lab_primary"] = p
        q, par = platt(p[v], y[v], p, intercept=not ten)
        out["p__platt"] = np.clip(q, 1e-3, 1 - 1e-3)
        out["p__isotonic"] = np.clip(isotonic(p[v], y[v], p, ten), 1e-3, 1 - 1e-3)
        models = {"lab_primary": md(f"{src} primary '{prim}' as saved"),
                  "platt": md("Platt scaling on logit(p)" + (" (no intercept)" if ten else ""), params=par),
                  "isotonic": md("isotonic regression")}
        if not ten:
            q, par = beta(p[v], y[v], p)
            out["p__beta"] = np.clip(q, 1e-3, 1 - 1e-3)
            models["beta"] = md("beta calibration", params=par)
        save(f"MATH-E{i:02d}", meta, meta["sport"], f"Recalibration of {src} primary ({prim})", "binary", out,
             "lab_primary", "platt", models, ["MATH-H01"], 0.002, "recal_ensemble", WEAK)


def pool_weights(Z, y):
    def f(w):
        p = sig(Z @ w)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)), Z.T @ (p - y) / len(y)
    k = Z.shape[1]
    return minimize(f, np.full(k, 1 / k), jac=True, bounds=[(0, None)] * k, method="L-BFGS-B",
                    options={"ftol": 1e-12, "maxiter": 2000}).x


def ensembles():
    for i, (name, (prim_src, members)) in enumerate(POOLS.items(), 10):
        meta, df = experiment.load(prim_src)
        ten = meta["sport"] == "tennis"
        out = df[["event_id", "event_time", "season", "split", "y"]].copy()
        cols = []
        for src, names in members.items():
            _, d = experiment.load(src)
            d = d.set_index("event_id")
            common = out.event_id[out.event_id.isin(d.index)]
            out = out[out.event_id.isin(common)].reset_index(drop=True)
            assert (d.loc[out.event_id, "y"].to_numpy() == out.y.to_numpy()).all(), src
            assert (d.loc[out.event_id, "split"].to_numpy() == out.split.to_numpy()).all(), src
            for n in names:
                c = f"{src}:{n}"
                out[c] = d.loc[out.event_id, f"p__{n}"].to_numpy(float)
                cols.append(c)
        Z = logit(out[cols].to_numpy(float))
        y = out.y.to_numpy(float)
        v = (out.split == "val").to_numpy()
        w = pool_weights(Z[v], y[v])
        st = LogisticRegression(C=1.0, fit_intercept=not ten, max_iter=10000).fit(Z[v], y[v])
        prim = f"{prim_src}:{meta['primary']}"
        res = out[["event_id", "event_time", "season", "split", "y"]].copy()
        res["p__lab_primary"] = out[prim]
        res["p__log_pool"] = sig(Z @ w)
        res["p__stack"] = st.predict_proba(Z)[:, 1]
        save(f"MATH-E{i}", meta, meta["sport"], f"{name.upper()} ensemble of {len(cols)} lab win models", "binary", res,
             "lab_primary", "log_pool",
             {"lab_primary": md(f"{prim} as saved"),
              "log_pool": md("log-opinion pool, val-fitted non-negative weights", "medium",
                             {"weights": {c: round(float(a), 4) for c, a in zip(cols, w)}}),
              "stack": md("logistic stacking C=1", "medium",
                          {"coef": {c: round(float(a), 4) for c, a in zip(cols, st.coef_[0])}})},
             ["MATH-H02"], 0.002, "recal_ensemble", WEAK)


if __name__ == "__main__":
    recalibration()
    ensembles()
