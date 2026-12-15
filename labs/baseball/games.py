"""MLB-E01: home-team win probability (home rate, records, Elo, Elo+SP, logistic, boosting, ablations)."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from apex import SEED, experiment, metrics as M
from labs.baseball.common import OUT

RETRO_SRC = "Retrosheet season CSVs 2015-2026 (free, attribution required)"
ATTR = ("The information used here was obtained free of charge from and is copyrighted by Retrosheet. "
        "Interested parties may contact Retrosheet at 20 Sunset Rd., Newark, DE 19711.")


def split_of(season):
    return np.select([season == 2015, season <= 2021, season <= 2023], ["warmup", "train", "val"], "test")


def elo_run(f, k, hfa, regress, mov):
    r, season, out = {}, None, np.empty(len(f))
    for date, d in f.groupby("date", sort=True):
        s = d.season.iloc[0]
        if s != season:
            r = {t: 1500 + (v - 1500) * (1 - regress) for t, v in r.items()}
            season = s
        upd = []
        for i, g in zip(d.index, d.itertuples()):
            diff = r.get(g.home, 1500) + hfa - r.get(g.away, 1500)
            p = 1 / (1 + 10 ** (-diff / 400))
            out[i] = p
            margin = abs(g.hruns - g.vruns)
            mult = np.log1p(margin) if mov else 1.0
            upd.append((g.home, g.away, k * mult * ((g.hruns > g.vruns) - p)))
        for h, a, u in upd:
            r[h] = r.get(h, 1500) + u
            r[a] = r.get(a, 1500) - u
    return np.clip(out, 1e-4, 1 - 1e-4), r


def logit(p):
    return np.log(p / (1 - p))


def design(f):
    X = pd.DataFrame(index=f.index)
    X["elo"] = f.elo_logit
    for c in ("wp_prev", "wp_std", "rd_std", "off", "def", "sp_fip", "sp_ra", "sp_depth", "sp_rest",
              "bp_fip", "bp_ra", "bp_load1", "bp_load3", "rest"):
        X[c] = f[f"h_{c}"] - f[f"a_{c}"]
    X["sp_exp"] = np.log1p(f.h_sp_bf) - np.log1p(f.a_sp_bf)
    X["park"] = f.park - 1
    X["park_x_elo"] = (f.park - 1) * f.elo_logit
    return X


GROUPS = {"starter": ["sp_fip", "sp_ra", "sp_depth", "sp_rest", "sp_exp"],
          "bullpen_quality": ["bp_fip", "bp_ra"],
          "bullpen_workload": ["bp_load1", "bp_load3"],
          "rest": ["rest", "sp_rest"],
          "park": ["park", "park_x_elo"]}


def fit_logit(X, y, tr, va):
    best = None
    for C in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[tr], y[tr])
        ll = M.log_loss(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or ll < best[0]:
            best = (ll, C, m)
    return best[2].predict_proba(X)[:, 1], best[1]


def main():
    f = pd.read_parquet(OUT / "game_features.parquet").sort_values(["date", "number", "gid"]).reset_index(drop=True)
    y = (f.hruns > f.vruns).astype(float).to_numpy()
    sp = split_of(f.season)
    tr, va = sp == "train", sp == "val"

    grid = []
    for k in (2, 3, 4, 6, 8, 10):
        for hfa in (10, 14, 18, 24, 30):
            for reg in (0.25, 0.4, 0.55, 0.7):
                for mov in (False, True):
                    p, _ = elo_run(f, k / (1.6 if mov else 1), hfa, reg, mov)
                    grid.append((M.log_loss(y[va], p[va]), k, hfa, reg, mov))
    best = min(grid)
    _, k, hfa, reg, mov = best
    f["elo_p"], ratings = elo_run(f, k / (1.6 if mov else 1), hfa, reg, mov)
    f["elo_logit"] = logit(f.elo_p)
    X = design(f)

    preds = {"home_rate": np.full(len(f), y[tr].mean()), "elo": f.elo_p.to_numpy()}
    params = {"home_rate": {"p": float(y[tr].mean())}, "elo": {"k": k, "hfa": hfa, "regress": reg, "mov": mov}}
    sets = {"prev_record": ["wp_prev"], "std_record": ["wp_std", "rd_std"],
            "elo_sp": ["elo", "sp_fip", "sp_ra"], "logit_full": list(X.columns)}
    for gname, cols in GROUPS.items():
        sets[f"logit_no_{gname}"] = [c for c in X.columns if c not in cols]
    for name, cols in sets.items():
        preds[name], C = fit_logit(X[cols], y, tr, va)
        params[name] = {"C": C, "features": cols}

    best = None
    for depth, lr, it, leaf in ((2, 0.01, 200, 200), (2, 0.01, 400, 200), (2, 0.03, 150, 300),
                                (3, 0.01, 300, 300), (3, 0.03, 100, 500)):
        m = HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=it, min_samples_leaf=leaf,
                                           early_stopping=False, random_state=SEED).fit(X[tr], y[tr])
        ll = M.log_loss(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or ll < best[0]:
            best = (ll, dict(max_depth=depth, learning_rate=lr, max_iter=it, min_samples_leaf=leaf), m)
    preds["gbm_full"], params["gbm_full"] = best[2].predict_proba(X)[:, 1], best[1]

    keep = (sp == "val") | (sp == "test")
    out = pd.DataFrame({"event_id": f.gid, "event_time": f.date, "season": f.season, "split": sp, "y": y})
    for n, p in preds.items():
        out[f"p__{n}"] = p
    out["group__park"] = f.site
    out = out[keep]
    desc = {"home_rate": "constant training home win rate", "elo": "Elo tuned on validation",
            "prev_record": "logistic on previous-season win% difference",
            "std_record": "logistic on season-to-date record and run differential",
            "elo_sp": "logistic on Elo logit and starting-pitcher FIP/RA difference",
            "logit_full": "L2 logistic on Elo, records, run rates, starter, bullpen, rest, park",
            "gbm_full": "histogram gradient boosting on the logit_full features"}
    models = {n: {"description": desc.get(n, "ablation of logit_full"), "params": params[n],
                  "complexity": "constant" if n == "home_rate" else "low"} for n in preds}
    models["gbm_full"]["complexity"] = "medium"
    meta = {
        "id": "MLB-E01", "agent": "apex-baseball", "sport": "mlb",
        "title": "Home-team win probability: records, Elo, starter, bullpen, rest, park",
        "hypothesis_ids": ["MLB-H01", "MLB-H02", "MLB-H03", "MLB-H04", "MLB-H05"], "task": "binary",
        "dataset": {"sources": [RETRO_SRC], "attribution": ATTR,
                    "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int((sp == "test").sum()),
                    "train_period": "2016-2021 (2015 warm-up)", "val_period": "2022-2023",
                    "test_period": "2024-2026"},
        "models": models, "baseline": "elo", "primary": "logit_full",
        "ablations": [{"removed": g, "model": f"logit_no_{g}", "note": ", ".join(c)} for g, c in GROUPS.items()],
        "status": "Preliminary",
        "interpretation": "See research/reports/baseball.md; all numbers come from apex.scoring.",
        "weaknesses": "Starting-pitcher features assume the actual starter was announced pre-game. No lineups, "
                      "injuries or transactions. Bullpen quality is team-level, not by available arm.",
        "next_action": "Add projected lineups and per-reliever availability.",
        "run_command": "uv run python -m labs.baseball.features && uv run python -m labs.baseball.games",
    }
    experiment.save(meta, out)
    json.dump({"elo_params": params["elo"], "ratings": ratings}, open(OUT / "elo.json", "w"))
    print(params["elo"], {n: params[n].get("C") for n in sets}, params["gbm_full"])


if __name__ == "__main__":
    main()
