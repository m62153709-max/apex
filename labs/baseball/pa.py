"""MLB-E04/E05: plate-appearance strikeout and walk probability."""
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from apex import SEED, experiment, metrics as M
from labs.baseball.common import OUT, retro, YEARS
from labs.baseball.games import ATTR, RETRO_SRC, split_of

HALF = 365.0
PRIORS = (8, 15, 30, 60, 120, 250, 500)


def load():
    cols = ["gid", "batter", "pitcher", "bathand", "pithand", "pa", "k", "walk", "iw", "sh", "xi", "bat_f",
            "site", "vis_home", "date", "gametype", "pn"]
    frames = []
    for y in YEARS:
        d = retro(y, "plays", cols)
        d = d[(d.gametype == "regular") & (d.pa == 1)].copy()
        d["season"] = y
        frames.append(d)
    d = pd.concat(frames, ignore_index=True).sort_values(["date", "gid", "pn"]).reset_index(drop=True)
    d["day"] = (pd.to_datetime(d.date.astype(str), format="%Y%m%d") - pd.Timestamp("2015-01-01")).dt.days
    first = d.groupby(["gid", "vis_home"]).pitcher.transform("first")   # per batting side = opposing starter
    d["is_sp"] = (d.pitcher == first).astype(int)
    d["tto"] = np.minimum(d.groupby(["gid", "pitcher"]).cumcount() // 9 + 1, 4)
    d["pit_bat"] = (d.bat_f == 1).astype(int)
    d = d[(d.iw != 1) & (d.sh != 1) & (d.xi != 1)].reset_index(drop=True)
    d["bb"] = d.walk.astype(int)
    d["home_bat"] = d.vis_home.astype(int)
    d["event_id"] = d.gid + "-" + d.groupby("gid").cumcount().astype(str)
    assert not d.event_id.duplicated().any()
    return d


def asof(d, keys):
    """Decayed (n, k, bb) per key using only strictly earlier days."""
    g = d.groupby(keys + ["day"], sort=True)[["k", "bb"]].agg(["sum", "size"])
    arr = np.column_stack([g[("k", "size")], g[("k", "sum")], g[("bb", "sum")]]).astype(float)
    idx = g.index.to_frame(index=False)
    key = idx[keys].astype(str).agg("|".join, axis=1).to_numpy() if len(keys) > 1 else idx[keys[0]].to_numpy()
    days = idx.day.to_numpy()
    out = np.zeros_like(arr)
    state, last_key, last_day = np.zeros(3), None, 0
    for i in range(len(arr)):
        if key[i] != last_key:
            state, last_key = np.zeros(3), key[i]
        else:
            state = state * 0.5 ** ((days[i] - last_day) / HALF)
        out[i] = state
        state = state + arr[i]
        last_day = days[i]
    res = pd.DataFrame(out, columns=["n", "k", "bb"], index=g.index)
    return res.reindex(pd.MultiIndex.from_frame(d[keys + ["day"]])).to_numpy()


def league(d, keys):
    """Trailing 365-day league rate, strictly earlier days, by optional group keys."""
    res = np.zeros((len(d), 2))
    groups = d.groupby(keys).indices if keys else {None: np.arange(len(d))}
    for _, ix in groups.items():
        s = d.iloc[ix].groupby("day")[["k", "bb"]].agg(["sum", "size"])
        full = s.reindex(range(int(d.day.max()) + 1), fill_value=0)
        roll = full.rolling(365, min_periods=1).sum().shift(1)
        for j, ev in enumerate(("k", "bb")):
            rate = (roll[(ev, "sum")] / roll[(ev, "size")]).bfill()
            res[ix, j] = rate.to_numpy()[d.day.to_numpy()[ix]]
    return res


def lo(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def inv(z):
    return 1 / (1 + np.exp(-z))


def shrink(c, prior, m, j):
    return (c[:, 1 + j] + m * prior) / (c[:, 0] + m)


def main():
    d = load()
    split = split_of(d.season)
    tr, va, te = split == "train", split == "val", split == "test"
    bat, pit = asof(d, ["batter"]), asof(d, ["pitcher"])
    bat_s, pit_s = asof(d, ["batter", "pithand"]), asof(d, ["pitcher", "bathand"])
    lg_all, lg_combo = league(d, []), league(d, ["bathand", "pithand"])
    lg_pb = league(d[["day", "k", "bb", "pit_bat"]], ["pit_bat"])
    park = d.groupby(["site", "season"])[["k", "bb"]].agg(["sum", "size"])
    season_rate = d.groupby("season")[["k", "bb"]].mean()
    print("PA", len(d), "test", int(te.sum()), flush=True)

    for j, (ev, exp_id, label) in enumerate((("k", "MLB-E04", "strikeout"), ("bb", "MLB-E05", "walk"))):
        y = d[ev].to_numpy(float)
        L, Lc = lg_all[:, j], lg_combo[:, j]
        base_b = np.where(d.pit_bat == 1, lg_pb[:, j], L)
        best_b = min(PRIORS, key=lambda m: M.log_loss(y[va], shrink(bat, base_b, m, j)[va]))
        best_p = min(PRIORS, key=lambda m: M.log_loss(y[va], shrink(pit, L, m, j)[va]))
        rb, rp = shrink(bat, base_b, best_b, j), shrink(pit, L, best_p, j)
        adj = lo(Lc) - lo(L)
        rbs = shrink(bat_s, inv(lo(rb) + adj), 2 * best_b, j)
        rps = shrink(pit_s, inv(lo(rp) + adj), 2 * best_p, j)
        # prior-season park multiplier for this outcome
        pf = np.zeros(len(d))
        cache = {}
        for site, season in d[["site", "season"]].drop_duplicates().itertuples(index=False):
            num = n = exp = 0.0
            for s in (season - 1, season - 2):
                if (site, s) in park.index:
                    k_, sz = park.loc[(site, s), (ev, "sum")], park.loc[(site, s), (ev, "size")]
                    num += k_; n += sz; exp += sz * season_rate.loc[s, ev]
            cache[(site, season)] = np.log((num + 3000 * (exp / n)) / (exp + 3000 * (exp / n))) if n else 0.0
        pf = np.array([cache[t] for t in zip(d.site, d.season)])

        X = pd.DataFrame({
            "b": lo(rb), "p": lo(rp), "bs": lo(rbs), "ps": lo(rps), "lg": lo(L), "lgc": lo(Lc),
            "same_hand": (d.bathand == d.pithand).astype(int), "bat_left": (d.bathand == "L").astype(int),
            "pit_left": (d.pithand == "L").astype(int), "tto": d.tto, "is_sp": d.is_sp, "home": d.home_bat,
            "park": pf, "bn": np.log1p(bat[:, 0]), "pn": np.log1p(pit[:, 0]), "pit_bat": d.pit_bat})
        preds = {"league": L, "batter": rb, "pitcher": rp,
                 "log5": inv(lo(rb) + lo(rp) - lo(L)), "log5_hand": inv(lo(rbs) + lo(rps) - lo(Lc))}
        params = {"batter": {"prior_pa": best_b}, "pitcher": {"prior_bf": best_p}}

        sets = {"logit": list(X.columns),
                "logit_no_hand": [c for c in X.columns if c not in ("bs", "ps", "lgc", "same_hand", "bat_left",
                                                                    "pit_left")],
                "logit_no_context": [c for c in X.columns if c not in ("tto", "is_sp", "home", "park")]}
        for name, cols in sets.items():
            best = None
            for C in (0.001, 0.01, 0.1, 1.0):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X.loc[tr, cols], y[tr])
                p = m.predict_proba(X[cols])[:, 1]
                ll = M.log_loss(y[va], p[va])
                if best is None or ll < best[0]:
                    best = (ll, C, p)
            preds[name], params[name] = best[2], {"C": best[1], "features": cols}

        gbm = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.02, max_depth=4, min_child_weight=200,
                                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, early_stopping_rounds=50,
                                eval_metric="logloss", n_jobs=2, random_state=SEED, tree_method="hist")
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        preds["gbm"] = gbm.predict_proba(X)[:, 1]
        params["gbm"] = {"max_depth": 4, "learning_rate": 0.02, "best_iteration": int(gbm.best_iteration)}

        keep = va | te
        out = pd.DataFrame({"event_id": d.event_id[keep], "event_time": pd.to_datetime(d.date[keep].astype(str)),
                            "season": d.season[keep], "split": split[keep], "y": y[keep]})
        for n, p in preds.items():
            out[f"p__{n}"] = np.clip(p[keep], 1e-5, 1 - 1e-5).astype("float32")
        desc = {"league": "trailing 365-day league rate", "batter": "shrunk batter rate",
                "pitcher": "shrunk pitcher rate", "log5": "odds-ratio of batter, pitcher, league",
                "log5_hand": "odds-ratio with handedness splits", "logit": "L2 logistic regression",
                "logit_no_hand": "ablation: no handedness", "logit_no_context": "ablation: no context",
                "gbm": "xgboost, early-stopped on validation"}
        models = {n: {"description": desc[n], "params": params.get(n, {}),
                      "complexity": "medium" if n == "gbm" else "low"} for n in preds}
        experiment.save({
            "id": exp_id, "agent": "apex-baseball", "sport": "mlb",
            "title": f"Plate-appearance {label} probability: rates, log5, logistic, boosting",
            "hypothesis_ids": ["MLB-H08", "MLB-H09", "MLB-H10"], "task": "binary",
            "dataset": {"sources": [RETRO_SRC], "attribution": ATTR, "n_train": int(tr.sum()),
                        "n_val": int(va.sum()), "n_test": int(te.sum()), "train_period": "2016-2021 (2015 warm-up)",
                        "val_period": "2022-2023", "test_period": "2024-2026"},
            "models": models, "baseline": "log5", "primary": "logit",
            "ablations": [{"removed": "handedness", "model": "logit_no_hand", "note": "splits and hand flags"},
                          {"removed": "context", "model": "logit_no_context", "note": "tto, starter, home, park"}],
            "status": "Preliminary", "interpretation": "See research/reports/baseball.md.",
            "weaknesses": "IBB, sacrifice bunts and catcher interference excluded. No pitch-level skill "
                          "(velocity, whiff rate), catcher or umpire. Matchup is taken as known at the start of the PA.",
            "next_action": "Add Statcast whiff/zone rates and umpire.",
            "run_command": "uv run python -m labs.baseball.pa"}, out)
        print(exp_id, params["batter"], params["pitcher"], params["gbm"], flush=True)


if __name__ == "__main__":
    main()
