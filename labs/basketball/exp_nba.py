"""BB-E01 NBA win probability, BB-E02 margin distribution, BB-E03 total distribution."""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from apex import experiment
from labs.basketball import common as C

SPLIT = C.NBA_SPLIT
RUN = "uv run python -m labs.basketball.exp_nba"


def rating_probs(g, df):
    """Elo's own probability formula (better on validation than a re-fitted map) and the home-rate baseline."""
    d = g.set_index("game_id").loc[df.game_id]
    df["p__elo_mov"] = 1 / (1 + 10 ** (-d.elo_diff.to_numpy() / 400))
    df["p__elo_wl"] = 1 / (1 + 10 ** (-d.elo_wl_diff.to_numpy() / 400))
    base = g[g.completed]
    rate = {s: (base[(base.season >= SPLIT["train"][0]) & (base.season < s)].margin > 0).mean() for s in df.season.unique()}
    df["p__home_rate"] = df.season.map(rate)
    return df


def win(g, val_only):
    specs = {"record": (C.logit, ["wp_diff", "home_court"]),
             "eff_ratings": (C.logit, ["eff_margin", "home_court"]),
             "logit_ratings": (C.logit, C.RATINGS),
             "logit_full": (C.logit, C.FULL),
             "gbm_full": (C.gbm_clf, C.FULL)}
    for grp, cols in C.GROUPS.items():
        specs[f"logit_full_minus_{grp}"] = (C.logit, [c for c in C.FULL if c not in cols])
    specs["ORACLE_upper_bound_not_a_forecast"] = (C.logit, C.FULL + ["oracle_diff"])
    return rating_probs(g, C.walk_forward(g, specs, "home_win", SPLIT, val_only, binary=True))


def margin(g, val_only):
    specs = {"const_home": (C.LinearRegression, ["home_court"]),
             "elo_linear": (C.LinearRegression, ["elo_diff", "home_court"]),
             "eff_ratings": (C.LinearRegression, ["eff_margin"]),
             "ridge_ratings": (C.ridge, C.RATINGS),
             "ridge_full": (C.ridge, C.FULL),
             "gbm_full": (C.gbm_reg, C.FULL),
             "ORACLE_upper_bound_not_a_forecast": (C.ridge, C.FULL + ["oracle_diff"])}
    for grp, cols in C.GROUPS.items():
        specs[f"ridge_full_minus_{grp}"] = (C.ridge, [c for c in C.FULL if c not in cols])
    return C.walk_forward(g, specs, "margin", SPLIT, val_only, binary=False)


def total(g, val_only):
    specs = {"league_avg": (C.LinearRegression, ["lg_total"]),
             "team_rolling10": (C.LinearRegression, ["roll_total"]),
             "eff_total": (C.LinearRegression, ["eff_total"]),
             "ridge_full": (C.ridge, C.TOTAL_FEATURES),
             "gbm_full": (C.gbm_reg, C.TOTAL_FEATURES)}
    return C.walk_forward(g, specs, "total", SPLIT, val_only, binary=False)


C.LinearRegression = LinearRegression


def save(exp_id, title, task, df, models, baseline, primary, hyps, interp, weak, nxt, ablations=None, status="Preliminary"):
    experiment.save({
        "id": exp_id, "agent": "basketball", "sport": "nba", "title": title, "hypothesis_ids": hyps, "task": task,
        "dataset": C.dataset_meta("nba", df, SPLIT, "all NBA regular-season, play-in and playoff games"),
        "models": models, "baseline": baseline, "primary": primary, "status": status, "interpretation": interp,
        "weaknesses": weak, "next_action": nxt, "run_command": RUN, "ablations": ablations}, df.drop(columns="game_id"))


def describe(names, extra=None):
    text = {"home_rate": ("historical home win rate (no team information)", 1),
            "record": ("logistic on season-to-date win percentage difference", 2),
            "elo_wl": ("Elo on win/loss only, tuned on validation", 2),
            "elo_mov": ("Elo with margin-of-victory multiplier, tuned on validation", 3),
            "eff_ratings": ("online opponent-adjusted efficiency and pace ratings", 4),
            "logit_ratings": ("logistic regression on Elo + efficiency ratings", 5),
            "logit_full": ("logistic regression: ratings, rest, travel, form, lagged availability", 6),
            "gbm_full": ("xgboost on the same features as logit_full", 8),
            "const_home": ("constant home margin", 1), "elo_linear": ("linear map of MOV-Elo difference", 3),
            "ridge_ratings": ("ridge on Elo + efficiency", 5), "ridge_full": ("ridge on all pre-game features", 6),
            "league_avg": ("trailing league average total", 1),
            "team_rolling10": ("average of both teams' last-10 game totals", 2),
            "eff_total": ("efficiency x pace expected total", 4),
            "ORACLE_upper_bound_not_a_forecast": ("adds who ACTUALLY played tonight: not knowable pre-game", 7)}
    out = {}
    for n in names:
        d, c = text.get(n, (f"ablation: {n}", 6))
        out[n] = {"description": d, "params": C.GBM if n.startswith("gbm") else {}, "complexity": c}
    return out


def main(val_only=False):
    g = C.nba_model_frame()
    g["home_win"] = (g.margin > 0).astype(int)
    frames = {"win": win(g, val_only), "margin": margin(g, val_only), "total": total(g, val_only)}
    for k, df in frames.items():
        print(k)
        C.quick_val(df, k == "win")
    if val_only:
        return
    names = lambda df, pre: [c[len(pre):] for c in df if c.startswith(pre)]
    ab = [{"removed": k, "model": f"logit_full_minus_{k}", "note": "compare with logit_full"} for k in C.GROUPS]
    ab.append({"added": "who actually played (oracle)", "model": "ORACLE_upper_bound_not_a_forecast",
               "note": "upper bound only"})
    save("BB-E01", "NBA win probability: ratings, context ablations", "binary", frames["win"],
         describe(names(frames["win"], "p__")), "elo_mov", "logit_full",
         ["BB-H01", "BB-H02", "BB-H09", "BB-H10", "BB-H11"],
         "Walk-forward comparison; see apex.scoring for numbers. ORACLE column is an information-value bound.",
         "No pre-game injury information in this experiment (see BB-E08); availability proxy is one game stale; "
         "2027 is a partial season. The ORACLE column is a coarse played/not-played value sum, not a strict upper "
         "bound (wording added after test).", "Add injury reports and lineup-level ratings.", ab)
    ab = [{"removed": k, "model": f"ridge_full_minus_{k}", "note": "compare with ridge_full"} for k in C.GROUPS]
    save("BB-E02", "NBA margin distribution (Gaussian)", "continuous", frames["margin"],
         describe(names(frames["margin"], "mu__")), "elo_linear", "ridge_full", ["BB-H03", "BB-H04", "BB-H05"],
         "Gaussian predictive distribution for home margin; sigma from training residuals.",
         "Homoscedastic Gaussian; key-margin discreteness ignored; no injury input.",
         "Heteroscedastic sigma and injury input.", ab)
    save("BB-E03", "NBA total points distribution (Gaussian)", "continuous", frames["total"],
         describe(names(frames["total"], "mu__")), "team_rolling10", "ridge_full", [],
         "Gaussian predictive distribution for combined score.",
         "Scoring environment drifts between seasons; overtime not modelled separately; no injury input.",
         "Faster-adapting league scoring level; lineup information.")


if __name__ == "__main__":
    main("--val-only" in sys.argv)
