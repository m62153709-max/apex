"""Shared helpers: rating signals with tuned parameters, season-by-season walk-forward fitting, saving."""
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from apex import PROCESSED, SEED
from labs.basketball.ratings import elo, efficiency
from labs.basketball.tune import SPLITS, load, eligible

OUT = PROCESSED / "basketball"
NBA_SPLIT, NCAAM_SPLIT = SPLITS["nba"], SPLITS["ncaam"]
SOURCES = {"nba": ["sportsdataverse-data espn_nba_team_boxscores / player_boxscores / schedules (CC-BY-4.0)",
                   "ESPN public scoreboard JSON (latest results, start times)"],
           "ncaam": ["sportsdataverse-data espn_mens_college_basketball_team_boxscores / schedules (CC-BY-4.0)",
                     "ESPN public scoreboard JSON (latest results, start times)"]}


def tuned():
    return json.loads((OUT / "tuned.json").read_text())


# experiments only treat results of games tipping at or before this instant as known (keeps reruns identical)
EVAL_CUTOFF = "2026-12-14T01:00Z"


def signals(sport: str, cutoff: str = EVAL_CUTOFF) -> pd.DataFrame:
    """Games with pre-game rating signals attached. cutoff=None uses every result available (forecasting)."""
    g, t = load(sport), tuned()[sport]
    if cutoff:
        g.loc[g.tip > pd.Timestamp(cutoff), "completed"] = False
    g = pd.concat([g, elo(g, **t["elo_mov"]), elo(g, **t["elo_wl"], mov=False).elo_diff.rename("elo_wl_diff"),
                   efficiency(g, **t["eff"])], axis=1)
    g["eligible"] = eligible(g, sport)
    g["margin"] = g.home_score - g.away_score
    g["total"] = g.home_score + g.away_score
    g["playoff"] = (g.season_type != 2).astype(int)
    return g


def nba_model_frame(cutoff: str = EVAL_CUTOFF) -> pd.DataFrame:
    g = signals("nba", cutoff)
    d = lambda a, b: g[a] - g[b]
    g["rest_diff"], g["g4_diff"], g["g7_diff"] = d("rest_h", "rest_a"), d("g4_h", "g4_a"), d("g7_h", "g7_a")
    g["miles_diff"], g["miles7_diff"] = d("miles_h", "miles_a") / 1000, d("miles7_h", "miles7_a") / 1000
    g["absmiles_sum"] = (g.miles_h + g.miles_a) / 1000
    g["wp_diff"], g["pd_diff"], g["last10_diff"] = d("wp_h", "wp_a"), d("pd_h", "pd_a"), d("last10_h", "last10_a")
    g["lag_diff"], g["inj_diff"] = d("lag_delta_h", "lag_delta_a"), d("inj_delta_h", "inj_delta_a")
    g["oracle_diff"] = d("oracle_delta_h", "oracle_delta_a")
    g["own3_diff"], g["opp3_diff"] = d("own3_h", "own3_a"), d("opp3_h", "opp3_a")
    g["neutral_i"] = g.neutral.astype(int)
    g["home_court"] = 1 - g.neutral_i
    # trailing team totals for the total-points models
    for side in ("h", "a"):
        g[f"roll_total_{side}"] = np.nan
    hist = {}
    rt = np.full((len(g), 2), np.nan)
    hid, aid, done, tot = g.home_id.to_numpy(), g.away_id.to_numpy(), g.completed.to_numpy(bool), g.total.to_numpy(float)
    last = []
    lg = np.zeros(len(g))
    for idx in g.groupby("date_et", sort=True).indices.values():
        for i in idx:
            lg[i] = np.mean(last[-300:]) if last else 205.0
            for j, t in enumerate((hid[i], aid[i])):
                h = hist.get(t)
                rt[i, j] = np.mean(h[-10:]) if h else lg[i]
        for i in idx:
            if done[i]:
                last.append(tot[i])
                for t in (hid[i], aid[i]):
                    hist.setdefault(t, []).append(tot[i])
    g["roll_total_h"], g["roll_total_a"], g["lg_total"] = rt[:, 0], rt[:, 1], lg
    g["roll_total"] = (g.roll_total_h + g.roll_total_a) / 2
    return g


RATINGS = ["elo_diff", "eff_margin", "home_court", "playoff"]
GROUPS = {"rest": ["rest_diff", "b2b_h", "b2b_a", "g4_diff", "g7_diff"],
          "travel": ["miles_diff", "miles7_diff", "tz_h", "tz_a", "altitude"],
          "form": ["wp_diff", "pd_diff", "last10_diff"],
          "availability_lagged": ["lag_diff"]}
FULL = RATINGS + [c for v in GROUPS.values() for c in v]
TOTAL_FEATURES = ["eff_total", "eff_pace", "lg_eff", "lg_pace", "lg_total", "roll_total", "b2b_h", "b2b_a",
                  "rest_h", "rest_a", "altitude", "playoff", "neutral_i", "absmiles_sum"]
GBM = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.02, "min_child_weight": 20, "subsample": 0.8,
       "colsample_bytree": 0.8, "reg_lambda": 5.0}


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))


def gbm_clf(params=None):
    return XGBClassifier(**(params or GBM), n_jobs=2, random_state=SEED, tree_method="hist", eval_metric="logloss")


def gbm_reg(params=None):
    return XGBRegressor(**(params or GBM), n_jobs=2, random_state=SEED, tree_method="hist")


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))


def seasons_of(split: dict, val_only: bool):
    v = list(range(split["val"][0], split["val"][1] + 1))
    return v if val_only else v + list(range(split["test"][0], split["test"][1] + 1))


def split_label(season, split):
    return "val" if season <= split["val"][1] else "test"


def walk_forward(g: pd.DataFrame, specs: dict, target: str, split: dict, val_only: bool, binary: bool,
                 first_train: int = None) -> pd.DataFrame:
    """specs: name -> (model factory, feature list). For each evaluation season, fit on all earlier seasons
    (from the first training season) and predict that season. Continuous models also get sigma = RMS of the
    training residuals."""
    first_train = first_train or split["train"][0]
    base = g[g.completed & g.eligible]
    frames = []
    for s in seasons_of(split, val_only):
        tr = base[(base.season >= first_train) & (base.season < s)]
        te = base[base.season == s]
        if te.empty:
            continue
        ids = te.game_id.astype(str)
        out = pd.DataFrame({"event_id": ids.values, "event_time": te.tip.values, "season": s,
                            "split": split_label(s, split), "y": te[target].astype(float).values,
                            "game_id": te.game_id.values})
        for name, (factory, feats) in specs.items():
            m = factory().fit(tr[feats].to_numpy(float), tr[target].to_numpy(float if not binary else int))
            if binary:
                out["p__" + name] = m.predict_proba(te[feats].to_numpy(float))[:, 1]
            else:
                out["mu__" + name] = m.predict(te[feats].to_numpy(float))
                res = tr[target].to_numpy(float) - m.predict(tr[feats].to_numpy(float))
                out["sigma__" + name] = float(np.sqrt(np.mean(res ** 2)))
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def quick_val(df: pd.DataFrame, binary: bool):
    from apex.metrics import log_loss, crps_gaussian_each
    v = df[df.split == "val"]
    y = v.y.to_numpy(float)
    if binary:
        for c in [c for c in v if c.startswith("p__")]:
            print(f"  val log_loss {c[3:]:28s} {log_loss(y, v[c].to_numpy(float)):.5f}")
    else:
        for c in [c for c in v if c.startswith("mu__")]:
            crps = np.mean(crps_gaussian_each(y, v[c].to_numpy(float), v["sigma__" + c[4:]].to_numpy(float)))
            print(f"  val crps {c[4:]:28s} {crps:.5f}  mae {np.mean(np.abs(y - v[c])):.5f}")


def dataset_meta(sport, df, split, note, first_train=None):
    first_train = first_train or split["train"][0]
    base = f"{first_train}-{split['train'][1]} (season = end year)"
    return {"sources": SOURCES[sport], "n_train": None, "n_val": int((df.split == "val").sum()),
            "n_test": int((df.split == "test").sum()), "train_period": base + "; walk-forward adds all earlier seasons",
            "val_period": f"{split['val'][0]}-{split['val'][1]}",
            "test_period": f"{split['test'][0]}-{split['test'][1]} (latest season partial)", "population": note}
