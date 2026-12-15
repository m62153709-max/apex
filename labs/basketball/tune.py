"""Tune rating-system hyperparameters on the VALIDATION seasons only (test seasons are never scored here).

Coordinate search; objective = validation log loss of a two-parameter logistic map of the pre-game margin
signal, the map itself being fitted on training seasons."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from apex import PROCESSED
from labs.basketball.ratings import elo, efficiency

OUT = PROCESSED / "basketball"
SPLITS = {"nba": {"train": (2006, 2018), "val": (2019, 2022), "test": (2023, 2027)},
          "ncaam": {"train": (2013, 2019), "val": (2020, 2022), "test": (2023, 2027)}}
GRIDS = {
    "nba": {
        "elo": {"k": [8, 12, 16, 20, 26], "hca": [30, 40, 50, 70, 90, 110], "carry": [0.4, 0.55, 0.65, 0.75, 0.85]},
        "eff": {"lr": [0.01, 0.02, 0.03, 0.045], "lr0": [0.2, 0.4, 0.7], "carry": [0.4, 0.55, 0.7, 0.85],
                "lr_pace": [0.03, 0.06, 0.1], "lr_lg": [0.002, 0.005, 0.01], "lr_hca": [0.0005, 0.002, 0.005]},
    },
    "ncaam": {
        "elo": {"k": [16, 24, 32, 44], "hca": [40, 50, 60, 80, 100, 120], "carry": [0.35, 0.45, 0.55, 0.7, 0.85, 0.95],
                "new": [0, 150, 300, 450]},
        "eff": {"lr": [0.01, 0.02, 0.04, 0.06, 0.08], "lr0": [0.3, 0.7, 1.2], "carry": [0.55, 0.7, 0.85, 0.95, 1.0],
                "lr_pace": [0.03, 0.06, 0.1], "lr_lg": [0.0005, 0.002, 0.005], "lr_hca": [0.00005, 0.0002, 0.001, 0.003],
                "new": [0, 6, 12, 18, 24, 30]},
    },
}
START = {"nba": {"elo": {"k": 16, "hca": 90, "carry": 0.75},
                 "eff": {"lr": 0.02, "lr0": 0.4, "carry": 0.7, "lr_pace": 0.06, "lr_lg": 0.005, "lr_hca": 0.002,
                         "mu0": 103.0, "pace0": 91.0, "hca0": 3.5, "regulation": 48}},
         "ncaam": {"elo": {"k": 32, "hca": 90, "carry": 0.7, "new": 150},
                   "eff": {"lr": 0.04, "lr0": 0.7, "carry": 0.7, "lr_pace": 0.06, "lr_lg": 0.002, "lr_hca": 0.001,
                           "mu0": 101.0, "pace0": 67.0, "hca0": 5.0, "regulation": 40, "new": 6}}}


def load(sport):
    if sport == "nba":
        return pd.read_parquet(OUT / "nba_features_base.parquet")
    g = pd.read_parquet(OUT / "ncaam_games.parquet")
    g = g[g.completed | (g.status_type_name == "STATUS_SCHEDULED")]
    return g.sort_values(["tip", "game_id"]).reset_index(drop=True)


def eligible(g, sport):
    """Evaluation universe. NCAAM: both teams played >=15 games the previous season (Division I proxy)."""
    if sport == "nba":
        return np.ones(len(g), bool)
    d = g[g.completed]
    n = pd.concat([d[["season", "home_id"]].set_axis(["s", "t"], axis=1),
                   d[["season", "away_id"]].set_axis(["s", "t"], axis=1)]).value_counts()
    ok = set((s + 1, t) for (s, t), c in n.items() if c >= 15)
    return np.array([(s, h) in ok and (s, a) in ok for s, h, a in zip(g.season, g.home_id, g.away_id)])


def objective(sig, g, sport, elig):
    y = (g.home_score > g.away_score).to_numpy().astype(int)
    masks = {k: g.season.between(*v).to_numpy() & g.completed.to_numpy() & elig for k, v in SPLITS[sport].items()}
    x = np.column_stack([sig, g.neutral.to_numpy(float)])
    m = LogisticRegression(C=1e6).fit(x[masks["train"]], y[masks["train"]])
    p = np.clip(m.predict_proba(x[masks["val"]])[:, 1], 1e-9, 1 - 1e-9)
    yy = y[masks["val"]]
    return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))


def search(fn, grid, start, passes=2):
    best = dict(start)
    best_v = fn(best)
    for _ in range(passes):
        for key, values in grid.items():
            for v in values:
                if v == best[key]:
                    continue
                cand = {**best, key: v}
                s = fn(cand)
                if s < best_v - 1e-6:
                    best, best_v = cand, s
    return best, best_v


def main():
    out = {}
    for sport in ("nba", "ncaam"):
        g = load(sport)
        e = eligible(g, sport)
        res = {}
        res["elo_mov"], v = search(lambda p: objective(elo(g, **p).elo_diff.to_numpy(), g, sport, e),
                                   GRIDS[sport]["elo"], START[sport]["elo"])
        print(sport, "elo_mov", res["elo_mov"], v, flush=True)
        plain_grid = {**GRIDS[sport]["elo"], "k": [8, 12, 16, 20, 26, 32, 44, 60]}
        res["elo_wl"], v = search(lambda p: objective(elo(g, **p, mov=False).elo_diff.to_numpy(), g, sport, e),
                                  plain_grid, {**res["elo_mov"], "k": 20})
        print(sport, "elo_wl", res["elo_wl"], v, flush=True)
        res["eff"], v = search(lambda p: objective(efficiency(g, **p).eff_margin.to_numpy(), g, sport, e),
                               GRIDS[sport]["eff"], START[sport]["eff"])
        print(sport, "eff", res["eff"], v, flush=True)
        out[sport] = res
    (OUT / "tuned.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
