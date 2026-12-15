"""BB-E06 NCAAM win probability, BB-E07 NCAAM margin distribution."""
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from apex import experiment
from labs.basketball import common as C

SPLIT = C.NCAAM_SPLIT
RUN = "uv run python -m labs.basketball.exp_ncaam"


def frame(cutoff=C.EVAL_CUTOFF):
    g = C.signals("ncaam", cutoff)
    g["home_court"] = 1 - g.neutral.astype(int)
    g["home_win"] = (g.margin > 0).astype(int)
    hist = defaultdict(lambda: {"season": None, "prev": (0.5, 0.0)})
    rows = np.zeros((len(g), 7))
    hid, aid, season, done = g.home_id.to_numpy(), g.away_id.to_numpy(), g.season.to_numpy(), g.completed.to_numpy(bool)
    margin, dates = g.margin.to_numpy(float), pd.to_datetime(g.date_et).to_numpy()
    for idx in g.groupby("date_et", sort=True).indices.values():
        for i in idx:
            vals = []
            for t in (hid[i], aid[i]):
                s = hist[t]
                if s["season"] != season[i]:
                    if s["season"] is not None and s["n"]:
                        s["prev"] = (s["w"] / s["n"], s["pd"] / s["n"])
                    s.update(season=season[i], w=0, n=0, pd=0.0, last=None)
                rest = min((dates[i] - s["last"]) / np.timedelta64(1, "D") - 1, 7) if s["last"] is not None else 7
                vals.append(((s["w"] + 5 * s["prev"][0]) / (s["n"] + 5), (s["pd"] + 5 * s["prev"][1]) / (s["n"] + 5), rest, s["n"]))
            (hw, hp, hr, hn), (aw, ap, ar, an) = vals
            rows[i] = (hw - aw, hp - ap, hr - ar, int(hr == 0), int(ar == 0), min(hn, an), hr)
        for i in idx:
            for t, m in ((hid[i], margin[i]), (aid[i], -margin[i])):
                s = hist[t]
                s["last"] = dates[i]
                if done[i]:
                    s["n"] += 1
                    s["w"] += int(m > 0)
                    s["pd"] += float(np.clip(m, -30, 30))
    for j, c in enumerate(["wp_diff", "pd_diff", "rest_diff", "b2b_h", "b2b_a", "min_gp", "rest_h"]):
        g[c] = rows[:, j]
    g["early"] = 1 / (1 + g.min_gp)
    g["elo_x_early"], g["eff_x_early"] = g.elo_diff * g.early, g.eff_margin * g.early
    g["conf_game"] = g.conference_competition.fillna(False).astype(int)
    return g


RATINGS = ["elo_diff", "eff_margin", "home_court"]
FULL = RATINGS + ["wp_diff", "pd_diff", "rest_diff", "b2b_h", "b2b_a", "early", "elo_x_early", "eff_x_early",
                  "conf_game", "playoff"]


def main(val_only=False):
    g = frame()
    specs = {"record": (C.logit, ["wp_diff", "home_court"]), "eff_ratings": (C.logit, ["eff_margin", "home_court"]),
             "logit_ratings": (C.logit, RATINGS), "elo_mov": (C.logit, ["elo_diff", "home_court"]),
             "elo_wl": (C.logit, ["elo_wl_diff", "home_court"]), "logit_full": (C.logit, FULL), "gbm_full": (C.gbm_clf, FULL)}
    w = C.walk_forward(g, specs, "home_win", SPLIT, val_only, binary=True)
    d = g.set_index("game_id").loc[w.game_id]
    base = g[g.completed & g.eligible & ~g.neutral.astype(bool)]
    rate = {s: (base[(base.season >= SPLIT["train"][0]) & (base.season < s)].margin > 0).mean() for s in w.season.unique()}
    w["p__home_rate"] = np.where(d.neutral.to_numpy(bool), 0.5, w.season.map(rate))
    w["group__neutral"] = d.neutral.to_numpy(int)
    mspecs = {"elo_linear": (LinearRegression, ["elo_diff", "home_court"]),
              "eff_ratings": (LinearRegression, ["eff_margin"]), "ridge_ratings": (C.ridge, RATINGS),
              "ridge_full": (C.ridge, FULL), "gbm_full": (C.gbm_reg, FULL),
              "const_home": (LinearRegression, ["home_court"])}
    m = C.walk_forward(g, mspecs, "margin", SPLIT, val_only, binary=False)
    print("win")
    C.quick_val(w, True)
    print("margin")
    C.quick_val(m, False)
    if val_only:
        return
    pop = "games where both teams played >=15 games the previous season (Division I proxy), incl. neutral sites"
    desc = lambda names: {n: {"description": n.replace("_", " "), "params": C.GBM if n.startswith("gbm") else {},
                              "complexity": {"home_rate": 1, "const_home": 1, "record": 2, "elo_wl": 2, "elo_mov": 3,
                                             "elo_linear": 3, "eff_ratings": 4, "gbm_full": 8}.get(n, 6)} for n in names}
    for exp_id, title, task, df, pre, baseline, primary, hyps in (
            ("BB-E06", "NCAAM win probability", "binary", w, "p__", "elo_mov", "logit_full", ["BB-H01", "BB-H02", "BB-H14"]),
            ("BB-E07", "NCAAM margin distribution (Gaussian)", "continuous", m, "mu__", "elo_linear", "ridge_full", ["BB-H02"])):
        experiment.save({
            "id": exp_id, "agent": "basketball", "sport": "ncaam", "title": title, "hypothesis_ids": hyps, "task": task,
            "dataset": C.dataset_meta("ncaam", df, SPLIT, pop),
            "models": desc([c[len(pre):] for c in df if c.startswith(pre)]), "baseline": baseline, "primary": primary,
            "status": "Preliminary", "interpretation": "Walk-forward NCAAM forecasting with opponent-adjusted ratings.",
            "weaknesses": "No roster/transfer/injury information at season start; neutral flag from ESPN; "
                          "Gaussian margin with constant sigma.",
            "next_action": "Preseason priors from returning minutes and transfers.", "run_command": RUN},
            df.drop(columns="game_id"))


if __name__ == "__main__":
    main("--val-only" in sys.argv)
