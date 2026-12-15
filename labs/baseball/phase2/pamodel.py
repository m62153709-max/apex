"""PA outcome models (tuned log5 baseline, multinomial logit, gbm). Saves MLB-E15 and the fitted models."""
import json
import pickle

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from apex import SEED, experiment
from labs.baseball.common import gameinfo
from labs.baseball.games import ATTR, RETRO_SRC
from labs.baseball.phase2 import data as D
from labs.baseball.phase2.rates import N_STATCAST, Rates

C = D.C
SRC = [RETRO_SRC, "sportsdataverse-data mlb_statcast 2015-2026 (Baseball Savant)", "Chadwick Bureau register (ids)"]


def mll(P, y, mask):
    return float(-np.mean(np.log(np.clip(P[mask][np.arange(mask.sum()), y[mask]], 1e-12, 1))))


class PAModel:
    """Holds the fitted estimators; predict(q) returns {model: (n x 7) probabilities}."""
    def __init__(self, scaler, logit, logit_nosc, gbm, park_weight):
        self.scaler, self.logit, self.logit_nosc, self.gbm, self.park_weight = scaler, logit, logit_nosc, gbm, park_weight

    def predict(self, R, q, chunk=250_000):
        out = {k: [] for k in ("log5", "multinom", "multinom_no_statcast", "gbm", "batter_only")}
        for i in range(0, len(q), chunk):
            part = q.iloc[i:i + chunk]
            X, base, r = R.features(part, self.park_weight)
            out["log5"].append(base.astype("float32"))
            b = r["bat_s"] * np.exp(self.park_weight * R.park_adj(part))
            out["batter_only"].append((b / b.sum(1, keepdims=True)).astype("float32"))
            out["gbm"].append(self.gbm.predict(xgb.DMatrix(X, base_margin=np.log(np.clip(base, 1e-8, 1))),
                                               iteration_range=(0, self.gbm.best_iteration + 1)).astype("float32"))
            Z = self.scaler.transform(X)
            out["multinom"].append(self.logit.predict_proba(Z).astype("float32"))
            out["multinom_no_statcast"].append(self.logit_nosc.predict_proba(Z[:, :-N_STATCAST]).astype("float32"))
        return {k: np.concatenate(v) for k, v in out.items()}


def build_rates():
    pa = D.plate_appearances()
    return pa, Rates(pa, D.statcast_daily())


def main():
    pa, R = build_rates()
    split = D.split_of(pa.season)
    keep = split != "warmup"
    q = pa[keep].reset_index(drop=True)
    split, y = split[keep], q.cls.to_numpy()
    tr, va, te = split == "train", split == "val", split == "test"
    print("PA", len(q), {s: int((split == s).sum()) for s in ("train", "val", "test")}, flush=True)

    R.tune(q[va].reset_index(drop=True), y[va])
    r = R.rates(q)
    park = R.park_adj(q)
    grid = {(w, s): mll(R.log5(r, park, w, s), y, va) for w in (0.0, 0.5, 1.0) for s in (True, False)}
    (park_weight, use_split) = min(grid, key=grid.get)
    assert use_split or grid[(park_weight, False)] < grid[(park_weight, True)]
    print("log5 grid", {str(k): round(v, 5) for k, v in grid.items()}, flush=True)
    del r, park
    X, base, _ = R.features(q, park_weight)
    print("features", X.shape, flush=True)

    scaler = StandardScaler().fit(X[tr])
    Z = scaler.transform(X).astype("float32")

    def fit_logit(Z_):
        best = None
        for C_ in (0.003, 0.03):
            m = LogisticRegression(C=C_, max_iter=150, tol=1e-4).fit(Z_[tr], y[tr])
            P = m.predict_proba(Z_[va])
            ll = float(-np.mean(np.log(np.clip(P[np.arange(va.sum()), y[va]], 1e-12, 1))))
            print("logit C", C_, ll, m.n_iter_, flush=True)
            if best is None or ll < best[0]:
                best = (ll, C_, m)
        return best

    _, c_full, logit = fit_logit(Z)
    _, c_nosc, logit_nosc = fit_logit(Z[:, :-N_STATCAST])

    margin = np.log(np.clip(base, 1e-8, 1))
    dtr = xgb.DMatrix(X[tr], label=y[tr], base_margin=margin[tr])
    dva = xgb.DMatrix(X[va], label=y[va], base_margin=margin[va])
    gbm = xgb.train({"objective": "multi:softprob", "num_class": C, "eta": 0.05, "max_depth": 4,
                     "min_child_weight": 100, "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 5.0,
                     "nthread": 2, "seed": SEED, "eval_metric": "mlogloss", "tree_method": "hist"},
                    dtr, num_boost_round=500, evals=[(dva, "val")], early_stopping_rounds=25, verbose_eval=50)
    del dtr, dva

    model = PAModel(scaler, logit, logit_nosc, gbm, park_weight)
    D.OUT2.mkdir(parents=True, exist_ok=True)
    with open(D.OUT2 / "pamodel.pkl", "wb") as f:
        pickle.dump({"model": model, "params": R.params, "use_split": use_split}, f)

    # observed-weather ablation at PA level (upper bound: scorer's game-time temperature and wind)
    g = gameinfo().set_index("gid")
    wx = np.column_stack([q.gid.map(g.temp).fillna(70.0) - 70.0, q.gid.map(g.wind_out).fillna(0.0)]).astype("float32")
    Zw = np.column_stack([Z, wx / np.array([15.0, 7.0], "float32")])
    _, c_wx, logit_wx = fit_logit(Zw)

    preds = {"league": r_league(R, q), "log5": base, "multinom": logit.predict_proba(Z),
             "multinom_no_statcast": logit_nosc.predict_proba(Z[:, :-N_STATCAST]),
             "multinom_obs_weather": logit_wx.predict_proba(Zw),
             "gbm": gbm.predict(xgb.DMatrix(X, base_margin=margin), iteration_range=(0, gbm.best_iteration + 1))}
    scored = va | te
    out = pd.DataFrame({"event_id": q.event_id[scored], "event_time": pd.to_datetime(q.date[scored].astype(str)),
                        "season": q.season[scored], "split": split[scored], "y": y[scored].astype(float)})
    for n, P in preds.items():
        P = np.clip(np.asarray(P, float)[scored], 1e-6, 1)
        P /= P.sum(1, keepdims=True)
        out[f"pmf__{n}"] = list(P.astype("float32"))
    params = {"rates(side,outcome)->(half_life_days,n0,split_mult)": {f"{a}_{D.CLASSES[c]}": v
                                                                     for (a, c), v in R.params.items()},
              "park_weight": park_weight, "C": c_full, "C_no_statcast": c_nosc, "C_weather": c_wx,
              "gbm_rounds": int(gbm.best_iteration), "classes": D.CLASSES}
    models = {n: {"description": d, "params": params if n == "multinom" else {}, "complexity": c} for n, d, c in (
        ("league", "trailing league rates", "constant"), ("log5", "tuned shrunk split rates, log5, park", "low"),
        ("multinom", "multinomial logit on rates, handedness, context, park, Statcast quality", "medium"),
        ("multinom_no_statcast", "ablation: no Statcast features", "medium"),
        ("multinom_obs_weather", "ablation: plus observed game temperature and wind (upper bound)", "medium"),
        ("gbm", "multiclass boosting with log5 as base margin", "high"))}
    experiment.save({
        "id": "MLB-E15", "phase": 2, "agent": "apex-baseball", "sport": "mlb",
        "title": "PA outcome (K, BB, 1B, 2B, 3B, HR, out): hierarchical log5 vs multinomial with Statcast quality",
        "hypothesis_ids": ["MLB-H15", "MLB-H16"], "task": "count",
        "dataset": {"sources": SRC, "attribution": ATTR, "n_train": int(tr.sum()), "n_val": int(va.sum()),
                    "n_test": int(te.sum()), "train_period": "2016-2021", "val_period": "2022-2023",
                    "test_period": "2024-2026"},
        "models": models, "baseline": "log5", "primary": "multinom",
        "ablations": [{"removed": "statcast", "model": "multinom_no_statcast", "note": "batted-ball and pitch quality"},
                      {"added": "observed weather", "model": "multinom_obs_weather", "note": "upper bound"}],
        "status": "Preliminary", "interpretation": "Multiclass log score is the pre-registered loss.",
        "weaknesses": "Test seasons 2024-2026 were seen in Phase I. Matchup is known at the start of the PA, so this is "
                      "not a pre-game forecast. Class order is arbitrary, so the scorer's CRPS column is only "
                      "indicative. No catcher or umpire.",
        "next_action": "Catcher and umpire effects; pitch-mix interaction.",
        "run_command": "uv run python -m labs.baseball.phase2.pamodel"}, out)
    print("saved E15", flush=True)


def r_league(R, q):
    L, Lc = R.base_rates(q)
    return Lc


if __name__ == "__main__":
    # run through the module path so that the pickled class is importable
    from labs.baseball.phase2 import pamodel
    pamodel.main()
