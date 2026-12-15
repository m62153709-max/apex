"""FROZEN evaluation over 2020-2027 (val 2020-22, test 2023-27 = previously examined seasons) and experiment saving.
Run once, after the pre-registration `research/reports/bb_ncaam_phase3_prereg.md`.  Heads are refit each season on all
earlier seasons (2013+). Saves BB-E49..E56, E58 via apex.experiment.save; E57 (out-of-era holdout) is run_holdout.py."""
import json
import numpy as np
import pandas as pd
from apex import experiment
from apex.metrics import crps_gaussian_each
from labs.basketball.phase3.ncaam import data as D, stage, heads as H, hybrid

SEASONS = list(range(2020, 2028))
RUN = "uv run python -m labs.basketball.phase3.ncaam.run_test"
Q_LEVELS = [float(x) for x in H.LEVELS]


def sig(tag):
    s = pd.read_parquet(D.P3 / f"sig_{tag}.parquet")
    if tag == "elo":
        s["mu"] = s.elo / 25.0
        s["v"] = 0.0
    return s


def head_frame(tag, head):
    d, out = stage.eval_heads(sig(tag), [head], SEASONS)
    return d, out[head]


def phase1_frame():
    """Phase I predictions aligned by game_id: win (E06) and margin (E07) for seasons 2020-2027."""
    _, p6 = experiment.load("BB-E06")
    _, p7 = experiment.load("BB-E07")
    a = p6[["event_id", "event_time", "season", "split", "y", "p__logit_full", "p__elo_mov"]]
    b = p7[["event_id", "mu__ridge_full", "sigma__ridge_full", "mu__elo_linear", "sigma__elo_linear"]]
    return a.merge(b, on="event_id")


def main():
    P1 = phase1_frame()
    P1["gid_key"] = P1.event_id.astype(int)
    win, mar, groups = {}, {}, None
    cache = {}
    plan_win = {"elo_tuned_G0": ("elo", "G0"), "kf_G0": ("kf", "G0"), "kf_T1v": ("kf", "T1v"), "kfc_G0": ("kfc", "G0"),
                "kfp_G0": ("kfp", "G0"), "kf_noconf_G0": ("kf_noconf", "G0"), "kf_static_G0": ("kf_static", "G0"),
                "kf_noclip_G0": ("kf_noclip", "G0"), "kf_hfix_G0": ("kf_hfix", "G0"), "kf_homog_G0": ("kf_homog", "G0")}
    plan_mar = {"elo_tuned_G1": ("elo", "G1"), "kf_G0": ("kf", "G0"), "kf_G1v": ("kf", "G1v"), "kf_T0": ("kf", "T0"),
                "kf_T1v": ("kf", "T1v"), "kf_M1": ("kf", "M1"), "kfp_T1v": ("kfp", "T1v"), "kfc_T1v": ("kfc", "T1v")}
    need = sorted(set(plan_win.values()) | set(plan_mar.values()))
    for tag, head in need:
        cache[(tag, head)] = head_frame(tag, head)
        print("done", tag, head, flush=True)
    base = cache[("kf", "G0")][0]
    ids = base[base.season >= 2020].copy()
    ids["event_id"] = ids.game_id.astype(int).astype(str)
    keep = ids.event_id.isin(set(P1.event_id))
    ids = ids[keep]
    out_w = P1.set_index("event_id").loc[ids.event_id][["event_time", "season", "split", "y", "p__logit_full", "p__elo_mov"]].reset_index()
    gid_of = dict(zip(ids.event_id, ids.index))
    ix = [gid_of[e] for e in out_w.event_id]
    for name, key in plan_win.items():
        out_w["p__" + name] = cache[key][1].loc[ix, "p"].to_numpy()
    out_w["p__phase1_logit_full"] = out_w.pop("p__logit_full")
    out_w["p__phase1_elo_mov"] = out_w.pop("p__elo_mov")
    h = hybrid.build("kf", val_only=False)
    h = h.set_index("event_id")
    out_w["p__hybrid_phase1_kf"] = h.loc[out_w.event_id, "p__hybrid_logit"].to_numpy()
    out_w["group__conf"] = ids.set_index("event_id").loc[out_w.event_id, "conf"].to_numpy(int)
    out_w["group__neutral"] = ids.set_index("event_id").loc[out_w.event_id, "neutral_i"].to_numpy(int)
    out_w["group__minplayed"] = np.minimum(ids.set_index("event_id").loc[out_w.event_id, "gp_h"].to_numpy(),
                                           ids.set_index("event_id").loc[out_w.event_id, "gp_a"].to_numpy())
    out_w["group__margin_pred"] = np.abs(cache[("kf", "G0")][1].loc[ix, "m"].to_numpy())
    out_w.to_parquet(D.P3 / "win_preds.parquet", index=False)
    # margin quantile frame
    out_m = out_w[["event_id", "event_time", "season", "split"]].copy()
    out_m["y"] = ids.set_index("event_id").loc[out_m.event_id, "margin"].to_numpy(float)
    from scipy.stats import norm
    for nm in ("ridge_full",):
        mu = P1.set_index("event_id").loc[out_m.event_id, "mu__" + nm].to_numpy(float)
        sg = P1.set_index("event_id").loc[out_m.event_id, "sigma__" + nm].to_numpy(float)
        out_m["q__phase1_" + nm] = list(mu[:, None] + sg[:, None] * norm.ppf(H.LEVELS)[None, :])
    for name, key in plan_mar.items():
        fr = cache[key][1].loc[ix]
        out_m["q__" + name] = list(fr[[f"q{i}" for i in range(len(H.LEVELS))]].to_numpy())
    out_m["group__conf"] = out_w.group__conf.values
    out_m.to_parquet(D.P3 / "margin_preds.parquet", index=False)
    save_all(out_w, out_m)


def meta(eid, title, task, df, models, baseline, primary, hyps, interp, weak):
    sp = D.SPLIT
    return {"id": eid, "agent": "basketball", "phase": 3, "workstream": "bb_ncaam", "sport": "ncaam", "title": title,
            "hypothesis_ids": hyps, "task": task,
            "dataset": {"sources": ["sportsdataverse-data ESPN-derived NCAAM schedules/team box (CC-BY-4.0)",
                                    "ESPN public scoreboard JSON (latest results)"],
                        "n_train": None, "n_val": int((df.split == "val").sum()), "n_test": int((df.split == "test").sum()),
                        "train_period": "2013-2019 (+ all earlier seasons; heads refit every season); ratings warm-up 2011-12",
                        "val_period": "2020-2022 (rolling-origin selection 2017-2022)",
                        "test_period": "2023-2027 (previously examined seasons; 2027 partial to 2026-12-13)",
                        "population": "games where both teams played >=15 games the previous season (Phase I Division I proxy)"},
            "models": models, "baseline": baseline, "primary": primary, "status": "Preliminary", "interpretation": interp,
            "weaknesses": weak, "next_action": "see research/reports/bb_ncaam_phase3.md", "run_command": RUN,
            "n_variants_tried": N_VARIANTS, "selection_data": "seasons 2017-2022 only (rolling-origin); test 2023-2027 scored once",
            "quantile_levels": Q_LEVELS if task == "quantile" else None}


N_VARIANTS = None


def desc(names, d):
    return {n: {"description": d.get(n, n.replace("_", " ")), "params": {}, "complexity": 5} for n in names}


WEAK = ("Previously examined seasons (2023-27 scored in Phase I): not clean evidence. Ratings are not tuned on them but Phase I "
        "baselines were. 2027 is partial (early season, large mismatches). No injuries/rosters except the continuity ablation.")


def save_all(w, m):
    global N_VARIANTS
    N_VARIANTS = json.loads((D.P3 / "n_variants.json").read_text())["total"] if (D.P3 / "n_variants.json").exists() else None
    cols = lambda df, pre: [c[len(pre):] for c in df if c.startswith(pre)]
    wn = cols(w, "p__")
    specs = [
        ("BB-E49", "NCAAM win: strong tuned Elo vs Phase I Elo/logit", ["phase1_elo_mov", "phase1_logit_full", "elo_tuned_G0"],
         "phase1_elo_mov", "elo_tuned_G0", ["BB-H49"]),
        ("BB-E50", "NCAAM win: hierarchical dynamic margin filter vs tuned Elo and Phase I logit",
         ["phase1_logit_full", "elo_tuned_G0", "kf_G0", "hybrid_phase1_kf"], "elo_tuned_G0", "kf_G0", ["BB-H50"]),
        ("BB-E52", "NCAAM win: possession (offence/defence/pace) state space vs margin filter",
         ["phase1_logit_full", "kf_G0", "kfp_G0"], "kf_G0", "kfp_G0", ["BB-H52"]),
        ("BB-E53", "NCAAM win probability tails: heavy-tailed heteroscedastic head vs Gaussian head",
         ["phase1_logit_full", "kf_G0", "kf_T1v"], "kf_G0", "kf_T1v", ["BB-H53"]),
        ("BB-E54", "NCAAM roster-continuity-dependent shrinkage", ["kf_G0", "kfc_G0"], "kf_G0", "kfc_G0", ["BB-H54"]),
        ("BB-E55", "NCAAM filter structure ablations (home-advantage state, conference prior, drift, clipping, noise)",
         ["kf_G0", "kf_hfix_G0", "kf_noconf_G0", "kf_static_G0", "kf_noclip_G0", "kf_homog_G0"], "kf_hfix_G0", "kf_G0", ["BB-H55"]),
        ("BB-E58", "NCAAM win: Phase I features + filter margin (does the filter add to the Phase I feature set?)",
         ["phase1_logit_full", "hybrid_phase1_kf"], "phase1_logit_full", "hybrid_phase1_kf", ["BB-H50"]),
    ]
    for eid, title, names, base, prim, hyps in specs:
        keepc = ["event_id", "event_time", "season", "split", "y"] + ["p__" + n for n in names] + [c for c in w if c.startswith("group__")]
        experiment.save(meta(eid, title, "binary", w, desc(names, {}), base, prim, hyps,
                             "Frozen specification evaluated walk-forward; see report for equations and tables.", WEAK), w[keepc])
    mn = cols(m, "q__")
    mspecs = [("BB-E51", "NCAAM margin distribution: filter + heavy-tailed/mixture heads vs Phase I Gaussian ridge",
               ["phase1_ridge_full", "elo_tuned_G1", "kf_G0", "kf_G1v", "kf_T0", "kf_T1v", "kf_M1"], "phase1_ridge_full", "kf_T1v", ["BB-H51"]),
              ("BB-E56", "NCAAM margin distribution: possession model and continuity variants",
               ["phase1_ridge_full", "kf_T1v", "kfp_T1v", "kfc_T1v"], "kf_T1v", "kfp_T1v", ["BB-H52", "BB-H54"])]
    for eid, title, names, base, prim, hyps in mspecs:
        keepc = ["event_id", "event_time", "season", "split", "y"] + ["q__" + n for n in names] + ["group__conf"]
        experiment.save(meta(eid, title, "quantile", m, desc(names, {}), base, prim, hyps,
                             "Predictive quantiles at 39 levels; CRPS via apex.", WEAK), m[keepc])
    print("saved")


if __name__ == "__main__":
    main()
