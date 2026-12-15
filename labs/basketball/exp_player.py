"""BB-E04 NBA player points, BB-E05 player minutes (distributions, conditional on the player appearing)."""
import sys
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from apex import experiment, PROCESSED
from labs.basketball import common as C
from labs.basketball.nba_features import injury_reports

OUT = PROCESSED / "basketball"
SPLIT = C.NBA_SPLIT
RUN = "uv run python -m labs.basketball.exp_player"
PARAMS = {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.03, "min_child_weight": 50, "subsample": 0.8,
          "colsample_bytree": 0.8, "reg_lambda": 5.0}


def player_frame():
    players = pd.read_parquet(OUT / "nba_players.parquet")
    p = players[players.minutes > 0].sort_values(["athlete_id", "tip"]).reset_index(drop=True)
    p["usage"] = p.field_goals_attempted + 0.44 * p.free_throws_attempted + p.turnovers
    p["starter_i"] = p.starter.astype(float)
    a = p.groupby("athlete_id", sort=False)
    p["career_n"] = a.cumcount()
    for col, short in (("points", "pts"), ("minutes", "min"), ("usage", "use"), ("starter_i", "st"),
                       ("field_goals_attempted", "fga"), ("three_point_field_goals_made", "fg3")):
        prior = a[col].shift(1)
        grp = prior.groupby(p.athlete_id, sort=False)
        for w in (3, 5, 10):
            p[f"{short}_r{w}"] = grp.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        p[f"{short}_ew"] = grp.transform(lambda x: x.ewm(alpha=0.12, adjust=True).mean())
    p["ppm_ew"] = p.pts_ew / p.min_ew.clip(lower=1)
    p["last_min"] = a.minutes.shift(1)
    p["last_starter"] = a.starter_i.shift(1)
    p["min_sd10"] = a.minutes.shift(1).groupby(p.athlete_id).rolling(10, min_periods=2).std().reset_index(level=0, drop=True)
    p["gap_days"] = (p.tip - a.tip.shift(1)).dt.total_seconds() / 86400
    p["changed_team"] = (a.team_id.shift(1) != p.team_id).astype(int)
    # season-to-date average, shrunk to previous season's average (weight 3 games)
    sg = p.groupby(["athlete_id", "season"], sort=False)
    n = sg.cumcount()
    for col, short in (("points", "pts"), ("minutes", "min")):
        cum = sg[col].cumsum() - p[col]
        season_mean = sg[col].mean().rename("m").reset_index()
        season_mean["season"] += 1
        prev = p[["athlete_id", "season"]].merge(season_mean, on=["athlete_id", "season"], how="left").m.to_numpy()
        prev = np.where(np.isnan(prev), p[f"{short}_r10"].fillna(p[col].mean() if False else 8.0 if short == "pts" else 18.0), prev)
        p[f"season_avg_{short}"] = (cum + 3 * prev) / (n + 3)
    p["season_n"] = n
    return p


def context(p):
    """Team game context from pre-game team ratings and teammate availability."""
    g = C.nba_model_frame()
    inj = injury_reports(g)
    sides = []
    for side, opp, sign in (("h", "a", 1), ("a", "h", -1)):
        sides.append(pd.DataFrame({
            "game_id": g.game_id, "team_id": g.home_id if side == "h" else g.away_id,
            "home": int(side == "h"), "rest": g[f"rest_{side}"], "b2b": g[f"b2b_{side}"], "g7": g[f"g7_{side}"],
            "exp_pts": (g.eff_total + sign * g.eff_margin) / 2, "exp_margin": sign * g.eff_margin,
            "exp_pace": g.eff_pace, "opp_def": g[f"def_{opp}"], "off": g[f"off_{side}"], "playoff": g.playoff,
            "tm_games": g[f"gp_{side}"]}))
    ctx = pd.concat(sides)
    # teammates: minutes vacated in the team's previous game, and minutes listed out on the injury report
    names = dict(zip(p.athlete_id, p.athlete_display_name))
    from labs.basketball.nba_features import norm_name
    names = {k: norm_name(v) for k, v in names.items()}
    by_game = {k: dict(zip(d.athlete_id, d.minutes)) for k, d in p.groupby(["game_id", "team_id"])}
    teams = defaultdict(lambda: {"season": None, "games": deque(maxlen=10)})
    emin, team_of = {}, {}
    vac, out_min, own = {}, {}, {}
    for r in g.itertuples():
        for t in (r.home_id, r.away_id):
            ts = teams[t]
            if ts["season"] != r.season:
                ts.update(season=r.season, games=deque(maxlen=10))
            ro = [a for a in set().union(*ts["games"]) if team_of[a] == t] if ts["games"] else []
            vac[(r.game_id, t)] = sum(emin[a] for a in ro if a not in ts["games"][-1]) if ro else 0.0
            listed = inj.get((r.game_id, t))
            if listed is None:
                out_min[(r.game_id, t)] = np.nan
            else:
                out_min[(r.game_id, t)] = sum(emin[a] * listed.get(names.get(a), 0.0) for a in ro)
                own[(r.game_id, t)] = listed
        if r.completed:
            for t in (r.home_id, r.away_id):
                tonight = by_game.get((r.game_id, t))
                if tonight is None:
                    continue
                for a, mn in tonight.items():
                    emin[a] = emin.get(a, mn) + 0.15 * (mn - emin.get(a, mn))
                    team_of[a] = t
                teams[t]["games"].append(set(tonight))
    keys = list(zip(ctx.game_id, ctx.team_id))
    ctx["vacated_min"] = [vac[k] for k in keys]
    ctx["listed_out_min"] = [out_min[k] for k in keys]
    p = p.merge(ctx, on=["game_id", "team_id"], how="left")
    p["own_p_out"] = [own[(g_, t)].get(names[a], 0.0) if (g_, t) in own else np.nan
                      for g_, t, a in zip(p.game_id, p.team_id, p.athlete_id)]
    # own availability is relative to the player: remove his own listed minutes from teammates' total
    p["listed_out_min"] = (p.listed_out_min - p.own_p_out * p.min_ew.fillna(0)).clip(lower=0)
    return p


FEATS = ([f"{s}_{w}" for s in ("pts", "min", "use") for w in ("r3", "r5", "r10", "ew")]
         + ["st_r3", "st_r10", "fga_r10", "fg3_r10", "ppm_ew", "last_min", "last_starter", "min_sd10", "gap_days",
            "changed_team", "season_avg_pts", "season_avg_min", "season_n", "career_n", "home", "rest", "b2b", "g7",
            "exp_pts", "exp_margin", "exp_pace", "opp_def", "off", "playoff", "tm_games", "vacated_min"])
INJ = ["listed_out_min", "own_p_out"]


def sigma_fit(mu, res):
    """Predictive sd = a + b*sqrt(mu), fitted on training absolute residuals (same form for every model)."""
    x = np.column_stack([np.ones_like(mu), np.sqrt(np.clip(mu, 0.5, None))])
    coef = np.linalg.lstsq(x, np.abs(res) * np.sqrt(np.pi / 2), rcond=None)[0]
    return lambda m: np.clip(coef[0] + coef[1] * np.sqrt(np.clip(m, 0.5, None)), 1.0, None)


def run(p, target, short, val_only):
    d = p[p.career_n >= 5]
    frames = []
    specs = {"season_avg": f"season_avg_{short}", "roll10": f"{short}_r10", "ewma": f"{short}_ew"}
    for s in C.seasons_of(SPLIT, val_only):
        tr, te = d[(d.season >= SPLIT["train"][0]) & (d.season < s)], d[d.season == s]
        if te.empty:
            continue
        out = pd.DataFrame({"event_id": (te.game_id.astype(str) + "_" + te.athlete_id.astype(str)).values,
                            "event_time": te.tip.values, "season": s, "split": C.split_label(s, SPLIT),
                            "y": te[target].astype(float).values})
        preds = {}
        for name, col in specs.items():
            preds[name] = (tr[col].to_numpy(float), te[col].to_numpy(float))
        for name, factory, feats in (("ridge", C.ridge, FEATS), ("gbm_full", lambda: C.gbm_reg(PARAMS), FEATS),
                                     ("gbm_plus_injury", lambda: C.gbm_reg(PARAMS), FEATS + INJ)):
            xtr, xte = tr[feats], te[feats]
            if name == "ridge":
                med = xtr.median()
                xtr, xte = xtr.fillna(med), xte.fillna(med)
            m = factory().fit(xtr.to_numpy(float), tr[target].to_numpy(float))
            preds[name] = (m.predict(xtr.to_numpy(float)), m.predict(xte.to_numpy(float)))
        y = tr[target].to_numpy(float)
        for name, (mtr, mte) in preds.items():
            mte = np.clip(mte, 0, None)
            out["mu__" + name] = mte
            out["sigma__" + name] = sigma_fit(mtr, y - mtr)(mte)
        out["group__starter_last_game"] = te.last_starter.fillna(0).astype(int).values
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def main(val_only=False):
    p = context(player_frame())
    p.to_parquet(OUT / "nba_player_frame.parquet", index=False)
    for target, short, exp_id, title in (("points", "pts", "BB-E04", "NBA player points distribution"),
                                         ("minutes", "min", "BB-E05", "NBA player minutes distribution")):
        df = run(p, target, short, val_only)
        print(target)
        C.quick_val(df, False)
        if val_only:
            continue
        desc = {"season_avg": ("season-to-date mean shrunk to previous season", 1), "roll10": ("last-10 appearance mean", 1),
                "ewma": ("exponentially weighted mean of past appearances", 2), "ridge": ("ridge on pre-game features", 5),
                "gbm_full": ("xgboost on pre-game features", 8),
                "gbm_plus_injury": ("gbm_full + injury report (own status, teammate minutes listed out); 2019+", 9)}
        experiment.save({
            "id": exp_id, "agent": "basketball", "sport": "nba", "title": title, "hypothesis_ids": ["BB-H13"],
            "task": "continuous",
            "dataset": C.dataset_meta("nba", df, SPLIT, "player-games with minutes>0 and >=5 prior appearances; "
                                      "CONDITIONAL on the player appearing (not knowable pre-game)"),
            "models": {k: {"description": v[0], "params": PARAMS if k.startswith("gbm") else {}, "complexity": v[1]}
                       for k, v in desc.items()},
            "baseline": "season_avg" if target == "points" else "roll10", "primary": "gbm_full", "status": "Preliminary",
            "interpretation": "Player distribution forecasts against rolling and season averages.",
            "weaknesses": "Scored only for players who appeared; Gaussian approximation to a non-negative, "
                          "discrete, skewed outcome; no confirmed starting lineups.",
            "next_action": "Quantile or count distributions; unconditional (availability x minutes) model.",
            "run_command": RUN,
            "ablations": [{"added": "injury report", "model": "gbm_plus_injury", "note": "vs gbm_full"}]}, df)


if __name__ == "__main__":
    main("--val-only" in sys.argv)
