"""Does today's starting pitcher add information over a proper baseline? MLB-E16 (win) and MLB-E17 (team runs).

Baseline: everything knowable without the announcement - tuned Elo, run differential, team run rates, rest, park,
bullpen and the quality of the team's recent rotation. Challenger: the same plus (today's starter - rotation) in
expected runs: PA-model run value against a league-average batter, times expected batters faced.
"""
import pickle

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apex import experiment, metrics as M
from labs.baseball.common import OUT
from labs.baseball.games import ATTR, elo_run, logit
from labs.baseball.runs import fit_r
from labs.baseball.phase2 import data as D
from labs.baseball.phase2.pamodel import SRC, PAModel  # noqa: F401
from labs.baseball.phase2.rates import Rates

RUN_VALUE = np.array([-0.27, -0.27, 0.32, 0.47, 0.78, 1.06, 1.40])  # linear weights: out, K, BB, 1B, 2B, 3B, HR
K = 30


def starter_values():
    with open(D.OUT2 / "pamodel.pkl", "rb") as f:
        saved = pickle.load(f)
    R = Rates(D.plate_appearances(), D.statcast_daily())
    R.params = saved["params"]
    st = pd.read_parquet(D.OUT2 / "starts.parquet").merge(
        pd.read_parquet(OUT / "game_features.parquet")[["gid", "site", "date"]], on="gid")
    people = D.players()
    hand = st.pitcher.map(people.throw).where(lambda x: x.isin(["L", "R"]), "R")
    v = {}
    for bh in "RL":
        q = pd.DataFrame({"day": st.day, "season": st.season, "site": st.site, "batter": "__generic__",
                          "pitcher": st.pitcher, "bathand": bh, "pithand": hand, "pit_bat": 0, "tto": 2, "is_sp": 1,
                          "home": 0})
        v[bh] = saved["model"].predict(R, q)["multinom"] @ RUN_VALUE
    st["v"] = 0.57 * v["R"] + 0.43 * v["L"]
    st = st.sort_values(["day", "gid"])
    st["v_rot"] = st.groupby("team").v.transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    st["v_rot"] = st.v_rot.fillna(st.v.shift(1).expanding().mean()).fillna(0.0)
    st["adj"] = (st.v - st.v_rot) * st.mu_ml
    return st[["gid", "team", "v", "v_rot", "adj", "mu_ml"]]


def fit_logit(X, y, tr, va):
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[tr], y[tr])
        ll = M.log_loss(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or ll < best[0]:
            best = (ll, C, m.predict_proba(X)[:, 1])
    return best[2], best[1]


def main():
    f = pd.read_parquet(OUT / "game_features.parquet").sort_values(["date", "number", "gid"]).reset_index(drop=True)
    y = (f.hruns > f.vruns).astype(float).to_numpy()
    split = D.split_of(f.season)
    tr, va = split == "train", split == "val"
    best = None
    for k in (2, 3, 4, 6, 8):
        for hfa in (14, 18, 24, 30):
            for reg in (0.25, 0.4, 0.55):
                for mov in (False, True):
                    p, _ = elo_run(f, k / (1.6 if mov else 1), hfa, reg, mov)
                    score = M.log_loss(y[va], p[va])
                    if best is None or score < best[0]:
                        best = (score, k, hfa, reg, mov, p)
    _, k, hfa, reg, mov, elo_p = best

    sv = starter_values().set_index(["gid", "team"])
    for side, col in (("h", "home"), ("a", "away")):
        ix = pd.MultiIndex.from_arrays([f.gid, f[col]])
        for c in ("v_rot", "adj", "v", "mu_ml"):
            f[f"{side}_{c}"] = sv[c].reindex(ix).to_numpy()
    f[[c for c in f.columns if c[2:] in ("v_rot", "adj", "v", "mu_ml")]] = (
        f[[c for c in f.columns if c[2:] in ("v_rot", "adj", "v", "mu_ml")]].fillna(0.0))

    X = pd.DataFrame({"elo": logit(elo_p)})
    for c in ("wp_prev", "wp_std", "rd_std", "off", "def", "rest", "bp_ra", "bp_fip", "v_rot"):
        X[c] = f[f"h_{c}"] - f[f"a_{c}"]
    X["park"] = f.park - 1
    preds, params = {"elo": elo_p}, {"elo": {"k": k, "hfa": hfa, "regress": reg, "mov": mov}}
    sets = {"no_announcement": list(X.columns)}
    X["adj"] = f.h_adj - f.a_adj
    sets["with_starter"] = sets["no_announcement"] + ["adj"]
    for c in ("sp_fip", "sp_ra", "sp_depth", "sp_rest"):
        X[c] = f[f"h_{c}"] - f[f"a_{c}"]
    sets["with_phase1_starter"] = sets["no_announcement"] + ["sp_fip", "sp_ra", "sp_depth", "sp_rest"]
    for name, cols in sets.items():
        preds[name], C = fit_logit(X[cols], y, tr, va)
        params[name] = {"C": C, "features": cols}

    keep = (split == "val") | (split == "test")
    out = pd.DataFrame({"event_id": f.gid, "event_time": f.date, "season": f.season, "split": split, "y": y})
    for n, p in preds.items():
        out[f"p__{n}"] = p
    desc = {"elo": "Elo tuned on validation", "no_announcement": "logistic: Elo, records, run rates, rest, bullpen, "
            "park, recent rotation quality (baseline)", "with_starter": "baseline + starter minus rotation, expected "
            "runs", "with_phase1_starter": "baseline + Phase I starter FIP/RA features"}
    common = {"phase": 2, "agent": "apex-baseball", "sport": "mlb", "status": "Preliminary",
              "weaknesses": "Test seasons 2024-2026 were seen in Phase I (including a starter effect). Actual starter "
                            "stands in for the announced probable. PA-model features are in-sample on the training "
                            "block. No lineups or injuries.",
              "next_action": "Confirm prospectively in 2027 with archived probables.",
              "run_command": "uv run python -m labs.baseball.phase2.pamodel && uv run python -m "
                             "labs.baseball.phase2.players && uv run python -m labs.baseball.phase2.team"}
    ds = {"sources": SRC, "attribution": ATTR, "train_period": "2016-2021", "val_period": "2022-2023",
          "test_period": "2024-2026"}
    experiment.save({**common, "id": "MLB-E16", "title": "Home win: value of the announced starter over a rotation-"
                     "aware baseline", "hypothesis_ids": ["MLB-H22"], "task": "binary",
                     "dataset": {**ds, "n_train": int(tr.sum()), "n_val": int(va.sum()),
                                 "n_test": int((split == "test").sum())},
                     "models": {n: {"description": d, "complexity": "low", "params": params[n]} for n, d in desc.items()},
                     "baseline": "no_announcement", "primary": "with_starter",
                     "interpretation": "Effect of knowing today's starter."}, out[keep])

    # team runs
    frames = []
    for side, opp, home in (("h", "a", 1), ("a", "h", 0)):
        frames.append(pd.DataFrame({
            "gid": f.gid, "date": f.date, "season": f.season, "side": side, "y": f.hruns if home else f.vruns,
            "lg": np.log(f.lg_rpg), "off": np.log(f[f"{side}_off"]), "def": np.log(f[f"{opp}_def"]),
            "bp": np.log(f[f"{opp}_bp_ra"]), "park": np.log(f.park), "home": home,
            "v_rot": f[f"{opp}_v_rot"] * 38, "adj": f[f"{opp}_adj"]}))
    d = pd.concat(frames, ignore_index=True).sort_values(["date", "gid", "side"]).reset_index(drop=True)
    d = d[D.split_of(d.season) != "warmup"].reset_index(drop=True)
    sp = D.split_of(d.season)
    runs = d.y.to_numpy(float)
    base_cols = ["off", "def", "bp", "park", "home", "v_rot"]
    out = pd.DataFrame({"event_id": d.gid + "-" + d.side, "event_time": d.date, "season": d.season, "split": sp,
                        "y": np.minimum(runs, K - 1)})
    models = {}
    for name, cols in (("negbin_no_announcement", base_cols), ("negbin_with_starter", base_cols + ["adj"])):
        Z = sm.add_constant(d[cols].astype(float))
        glm = sm.GLM(runs[sp == "train"], Z[sp == "train"], family=sm.families.Poisson(),
                     offset=d.lg[sp == "train"]).fit()
        mu = np.exp(Z.to_numpy() @ glm.params.to_numpy() + d.lg.to_numpy())
        r = fit_r(runs[sp == "train"], mu[sp == "train"])
        pmf = nbinom.pmf(np.arange(K)[None, :], r, (r / (r + mu))[:, None])
        pmf[:, -1] += np.maximum(1 - pmf.sum(1), 0)
        out[f"pmf__{name}"] = list((pmf / pmf.sum(1, keepdims=True)).astype("float32"))
        models[name] = {"description": "Poisson GLM mean, NegBin spread: " + ", ".join(cols), "complexity": "low",
                        "params": {"coef": {a: float(b) for a, b in glm.params.items()}, "dispersion_r": r}}
    out = out[sp != "train"]
    experiment.save({**common, "id": "MLB-E17", "title": "Team runs: value of the opposing announced starter over a "
                     "rotation-aware baseline", "hypothesis_ids": ["MLB-H22"], "task": "count",
                     "dataset": {**ds, "n_train": int((sp == "train").sum()), "n_val": int((sp == "val").sum()),
                                 "n_test": int((sp == "test").sum())},
                     "models": models, "baseline": "negbin_no_announcement", "primary": "negbin_with_starter",
                     "interpretation": "Effect of knowing the opposing starter."}, out)
    print("saved E16 E17", params["elo"], flush=True)


if __name__ == "__main__":
    main()
