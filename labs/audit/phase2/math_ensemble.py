"""Independent reimplementation of MATH-E14/E15 (tennis log-opinion pools) from the source prediction files.

No lab code is imported. `uv run python -m labs.audit.phase2.math_ensemble`
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from labs.audit.stats import logloss, cluster_test

P = Path("artifacts/predictions")
NAMES = ["rank", "elo", "surface_elo", "blend_elo", "logit", "gbm", "logit_core"]
TOUR = {"atp": ("TEN-E01", "TEN-E03", "MATH-E14"), "wta": ("TEN-E02", "TEN-E04", "MATH-E15")}


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_pool(Z, y):
    """Non-negative weights, no intercept (SLSQP from zero; a different optimiser and start from the lab)."""
    f = lambda w: float(logloss(y, 1 / (1 + np.exp(-Z @ w))).mean())
    g = lambda w: Z.T @ (1 / (1 + np.exp(-Z @ w)) - y) / len(y)
    r = minimize(f, np.zeros(Z.shape[1]), jac=g, method="SLSQP", bounds=[(0, None)] * Z.shape[1],
                 options={"ftol": 1e-12, "maxiter": 1000})
    return r.x


def compare(d, a, b):
    y = d.y.to_numpy(float)
    diff = logloss(y, a) - logloss(y, b)
    t = pd.to_datetime(d.event_time, utc=True)
    r = cluster_test(diff, t.dt.strftime("%Y-%m-%d"), n_boot=10000)
    w = cluster_test(diff, t.dt.strftime("%G-%V"), n_boot=4000)
    return {"mean": r["mean"], "ci95": [r["lo"], r["hi"]], "p": r["p"], "ci95_week": [w["lo"], w["hi"]],
            "p_week": w["p"], "by_season": {int(k): round(float(v), 5) for k, v in
                                            pd.Series(diff).groupby(d.season.to_numpy()).mean().items()}}


def run(tour):
    a, m, eid = TOUR[tour]
    d = pd.read_parquet(P / f"{a}.parquet")[["event_id", "event_time", "season", "split", "y"] + [f"p__{n}" for n in NAMES]]
    mk = pd.read_parquet(P / f"{m}.parquet")[["event_id", "y", "split", "p__markov"]]
    n = len(d)
    d = d.merge(mk, on="event_id", suffixes=("", "_m"), validate="1:1")
    assert len(d) == n and (d.y == d.y_m).all() and (d.split == d.split_m).all()
    cols = [f"p__{x}" for x in NAMES] + ["p__markov"]
    Z, y = lg(d[cols].to_numpy(float)), d.y.to_numpy(float)
    v, t = (d.split == "val").to_numpy(), (d.split == "test").to_numpy()
    dt = d[t]
    pt = lambda z, w: 1 / (1 + np.exp(-z @ w))
    w = fit_pool(Z[v], y[v])
    pool = pt(Z[t], w)
    lab = pd.read_parquet(P / f"{eid}.parquet").set_index("event_id").loc[dt.event_id, "p__log_pool"].to_numpy()
    prim = d.p__logit.to_numpy()[t]
    platt = pt(Z[:, [cols.index("p__logit")]], fit_pool(Z[v][:, [cols.index("p__logit")]], y[v]))[t]
    res = {"weights": dict(zip([c[3:] for c in cols], np.round(w, 4).tolist())),
           "max_abs_diff_vs_lab_pool": float(np.abs(pool - lab).max()),
           "pool_vs_primary": compare(dt, pool, prim),
           "pool_vs_recalibrated_primary": compare(dt, pool, platt),
           "equal_weight_pool_vs_primary": compare(dt, pt(Z[t], np.full(len(cols), 1 / len(cols))), prim)}
    keep = [i for i, c in enumerate(cols) if c != "p__markov"]
    res["pool_without_markov_vs_primary"] = compare(dt, pt(Z[t][:, keep], fit_pool(Z[v][:, keep], y[v])), prim)
    # walk-forward inside the test block: each test season's weights use val plus earlier test seasons
    wf = np.empty(len(d))
    for s in sorted(d.season[t].unique()):
        tr = (v | (t & (d.season < s).to_numpy()))
        m_ = t & (d.season == s).to_numpy()
        wf[m_] = pt(Z[m_], fit_pool(Z[tr], y[tr]))
    res["walk_forward_pool_vs_primary"] = compare(dt, wf[t], prim)
    return res


def main():
    out = {k: run(k) for k in TOUR}
    Path("labs/audit/phase2/math_ensemble.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
