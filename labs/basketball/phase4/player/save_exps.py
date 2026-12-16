"""Save BB-E59.. experiments (author statuses only) from frozen test outputs. usage: save_exps.py e59|e60|..."""
import json, sys
import numpy as np, pandas as pd
from apex import experiment
from labs.basketball.phase4.player import common as C
from labs.basketball.phase3.minutes import data as D

SRC = ["Phase II/III research frames (sportsdataverse box scores, official NBA injury reports)"]
COMMON = dict(agent="basketball", sport="nba", phase=4, selection_data="validation seasons 2023-2024 walk-forward; test 2025-27 seen (burned) seasons, evaluated once with the frozen spec",
              run_command="uv run python -m apex.resources run --name bb_p4 -- uv run python -m labs.basketball.phase4.player.<module> val|test")


def e59():
    f = C.load(); ch = json.load(open(C.OUT / "frozen_part.json"))
    sel = f.season.isin(C.TEST).to_numpy(); g = f[sel].reset_index(drop=True)
    preds = pd.DataFrame({"event_id": g.game_id.astype(str) + "_" + g.athlete_id.astype(int).astype(str) + "_" + g.team_id.astype(int).astype(str),
                          "event_time": pd.to_datetime(g.tip, utc=True), "season": g.season.astype(int), "split": "test", "y": g.played.astype(float)})
    for n in C.SETS:
        preds[f"p__{n}"] = np.concatenate([np.load(C.OUT / f"part_test_{n}_{ch[n]}_{s}.npy") for s in C.TEST]).astype(float)
    fp = pd.read_parquet(D.P3 / "final_play.parquet")
    fp["athlete_id"] = fp.event_id.str.split("_").str[1].astype("int64"); fp["game_id"] = fp.game_id.astype("int64")
    fp = fp.drop_duplicates(["game_id", "athlete_id"])
    g = g.assign(game_id=g.game_id.astype("int64"), athlete_id=g.athlete_id.astype("int64"))
    m = g[["game_id", "athlete_id"]].merge(fp[["game_id", "athlete_id", "p_hb_xgb", "p_phase2_xgb", "p_logit_absence"]], on=["game_id", "athlete_id"], how="left")
    for a, b in (("phase3_hb_xgb", "p_hb_xgb"), ("phase2_xgb", "p_phase2_xgb"), ("logit_absence", "p_logit_absence")):
        preds[f"p__{a}"] = np.clip(m[b].fillna(preds["p__full"]).to_numpy(float), 1e-4, 1 - 1e-4)
    preds = preds.drop_duplicates("event_id")
    models = {n: {"description": f"boosted participation, information set {n} ({', '.join(C.SETS[n])})", "params": C.CFG_CLF[ch[n]], "complexity": 5} for n in C.SETS}
    models.update({"phase3_hb_xgb": {"description": "Phase III BB-E19 hb_xgb (reference)", "params": {}, "complexity": 5},
                   "phase2_xgb": {"description": "Phase II xgb (reference)", "params": {}, "complexity": 5},
                   "logit_absence": {"description": "Phase III logistic with teammate absences (reference)", "params": {}, "complexity": 3}})
    return preds, models



from scipy.special import gammaln
from labs.basketball.phase3.perf import evalu as V
L9 = [.025, .05, .1, .25, .5, .75, .9, .95, .975]


def meta(id_, title, task, models, baseline, primary, status, interp, weak, n_test, extra=None):
    m = {"id": id_, "title": title, "hypothesis_ids": ["BB-P4-H1"], "task": task,
         "dataset": {"sources": SRC, "n_train": None, "n_val": None, "n_test": int(n_test), "train_period": "walk-forward", "val_period": "2023-2024",
                     "test_period": "2025-2027 seen seasons, one frozen evaluation", "population": "played rows, one per player-game"},
         "models": {k: {"description": v, "params": {}, "complexity": 3} for k, v in models.items()}, "baseline": baseline, "primary": primary,
         "status": status, "interpretation": interp, "weaknesses": weak, "next_action": "Independent audit.", "n_variants_tried": 140, **COMMON}
    if extra:
        m.update(extra)
    return m


def base_frame(f, idx, y):
    g = f.iloc[idx]
    return pd.DataFrame({"event_id": g.game_id.astype(str) + "_" + g.athlete_id.astype(int).astype(str) + "_" + g.team_id.astype(int).astype(str),
                         "event_time": pd.to_datetime(g.tip, utc=True).to_numpy(), "season": g.season.astype(int).to_numpy(), "split": "test", "y": y})


def e60():
    f = C.load(); ch = json.load(open(C.OUT / "frozen_min.json")); parts = {}
    from labs.basketball.phase4.player import min_ablate as MA
    out = None; qs = {}
    for name in ["full", "drop_VAC", "drop_ROLE", "drop_STATUS", "noreport", "base"]:
        for kind in ("gbm", "ridge"):
            if kind == "ridge" and name != "full":
                continue
            a = [np.load(C.OUT / f"min_test_{name}_{kind}_{ch[f'{name}|{kind}']}_{s}.npz") for s in C.TEST]
            idx = np.concatenate([x["idx"] for x in a]); qs[f"{name}_{kind}"] = np.concatenate([x["qu"] for x in a]).astype(float); out = idx
    df = base_frame(f, out, f["min"].to_numpy(float)[out])
    for k, v in qs.items():
        df[f"q__{k}"] = list(np.sort(v, axis=1))
    df = df.drop_duplicates("event_id")
    mods = {k: f"minutes quantiles (unconditional with BB-E19 participation), information set {k}" for k in qs}
    m = meta("BB-E60", "NBA minutes: information-source ablation, boosted vs ridge with identical information", "quantile", mods, "full_ridge", "full_gbm", "Preliminary",
             "Test conditional CRPS full 3.098; dropping teammate vacated minutes +0.100, role history +0.125, starter share +0.014, rest +0.006, own status +0.001 (ns). GBM vs ridge with same information ~0.11.",
             "Seen seasons; unconditional score uses the frozen BB-E19 participation OOF for every set; groups overlap.", len(df), {"quantile_levels": L9})
    return m, df


def perf_pmf(stat, name):
    a = [np.load(C.OUT / f"perf_test_{stat}_{name}_{s}.npz", allow_pickle=True) for s in C.TEST]
    cat = lambda k: np.concatenate([x[k] for x in a])
    pm = V.nb_pmf(cat("rate").astype(float) * cat("mins").astype(float), cat("phi").astype(float), {"pts": 71, "fg3a": 26}[stat])
    return cat("idx"), pm, cat("y")


def e61_62(stat, id_, title, names, baseline, primary, interp):
    f = C.load() if False else __import__("labs.basketball.phase4.player.perf_engine", fromlist=["x"]).load()
    idx, _, y = perf_pmf(stat, names[0])
    df = base_frame(f, idx, y)
    for n in names:
        _, pm, _ = perf_pmf(stat, n); df[f"pmf__{n}"] = list(pm.astype(float))
    df = df.drop_duplicates("event_id")
    mods = {n: f"NB rate model variant {n}" for n in names}
    return meta(id_, title, "count", mods, baseline, primary, "Inconclusive", interp, "Seen seasons; conditional on actual minutes.", len(df)), df


def e63(stat="pts"):
    f = __import__("labs.basketball.phase4.player.perf_engine", fromlist=["x"]).load()
    a = [np.load(C.OUT / f"gamqr_test_{stat}_{s}.npz", allow_pickle=True) for s in C.TEST]
    cat = lambda k: np.concatenate([x[k] for x in a])
    df = base_frame(f, cat("idx"), cat("y"))
    for k, nm in (("q_base", "nb_baseline"), ("q_aqr_30.0", "additive_qr"), ("q_xgbq", "boosted_qr"), ("q_gam_3.0", "nb_gam"), ("q_p2", "phase2_boost")):
        df[f"q__{nm}"] = list(np.sort(cat(k), axis=1))
    df = df.drop_duplicates("event_id")
    mods = {n: n for n in ("nb_baseline", "additive_qr", "boosted_qr", "nb_gam", "phase2_boost")}
    return meta("BB-E63", "NBA points given minutes: additive quantile regression / GAM / boosted QR vs NB simple baseline (MATH-E37)", "quantile", mods, "nb_baseline", "additive_qr",
                "Preliminary", "Quantile CRPS vs NB baseline, test: additive QR pts -1.36% [-1.48,-1.25], 3PM -1.11%, reb +0.07%, ast -0.15%; NB-GAM pts -0.64%; boosted QR +1.5% (reb) worse. Meets the 1% minimum for pts and 3PM only (CIs from 40-row blocks, approximate).", "Seen seasons; continuity-corrected NB quantiles for the baseline; conditional on minutes.", len(df), {"quantile_levels": L9}), df


def e64():
    f = __import__("labs.basketball.phase4.player.perf_engine", fromlist=["x"]).load()
    a = [np.load(C.OUT / f"cop_test_{s}.npz") for s in C.TEST]
    idx = np.concatenate([x["idx"] for x in a]); df = base_frame(f, idx, np.concatenate([x["y_pra"] for x in a]).astype(float))
    names = ["indep", "gauss", "t8", "emp", "s_indep", "s_gauss"]
    for n in names:
        df[f"q__{n}"] = list(np.sort(np.concatenate([x[f"{n}__qpra"] for x in a]).astype(float), axis=1))
    df = df.drop_duplicates("event_id")
    return meta("BB-E64", "NBA PRA given minutes: independence vs Gaussian/t/empirical copulas and structural pts=pts3+3x3PM", "quantile", {n: n for n in names}, "indep", "s_gauss", "Inconclusive",
                "PRA CRPS: indep 3.063, Gaussian 3.058, structural 3.051 (gain 0.012 < 0.03 minimum). Scaled energy score 0.8135 indep, 0.8093 Gaussian, 0.8077 structural (-0.71%, meets 0.5%). pts-3PM correlation: observed 0.663, independent 0.368, Gaussian 0.572, empirical 0.595, structural 0.658.", "Seen seasons; sample quantiles from 200 draws.", len(df), {"quantile_levels": L9}), df


def e65():
    f = C.load(); sel = f.season.isin(C.TEST).to_numpy(); g = f[sel].reset_index(drop=True)
    df = base_frame(f, np.flatnonzero(sel), g.played.to_numpy(float))
    for h in (1, 3, 6, 12, 24, 36):
        df[f"p__h{h}"] = np.concatenate([np.load(C.OUT / f"hor_test_{h}_{s}.npy") for s in C.TEST]).astype(float)
    df = df.drop_duplicates("event_id")
    return meta("BB-E65", "NBA participation by report horizon (1,3,6,12,24,36 h before tip)", "binary", {f"h{h}": f"boosted, report as of {h}h" for h in (1, 3, 6, 12, 24, 36)}, "h24", "h1",
                "Preliminary", "Test log loss 0.2035 (1h), 0.2244, 0.2463, 0.2812, 0.2907 (24h), 0.3546 (no report). Value of waiting from 24h to 1h: 0.087 [0.082, 0.092].",
                "Retrospective hourly report history; 2019-21 have about 6 reports per game.", len(df)), df


if __name__ == "__main__":
    which = sys.argv[1:]
    fn = {"e59": None, "e60": e60, "e61": lambda: e61_62("fg3a", "BB-E61", "3PA baseline regrid (extended decay grid) vs Phase II grid", ["base_old", "base_new"], "base_old", "base_new", "Extended grid selects the same decay and shrinkage; identical forecasts (tie)."),
          "e62": lambda: e61_62("pts", "BB-E62", "Opponent-adjusted player rates (team allowance history adjustment; position x role) vs unadjusted", ["base_new", "adjT1", "adjPR1500", "ctxPR1500"], "base_new", "adjT1", "Team-adjusted history -0.0004 CRPS on points (-0.01%), position x role worse; below 0.5% minimum."),
          "e63": e63, "e64": e64, "e65": e65}
    for w in which:
        m, df = fn[w]()
        experiment.save(m, df); print("saved", m["id"], len(df))
