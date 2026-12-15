"""BB-E57 out-of-era holdout, ONE look (PROTOCOL_HOLDOUT.md): NCAAM 2008-2010 (warm-up 2005-2007). Frozen structure and
hyper-parameters (2017-22 selection); heads and Phase I logit refit inside the window (train 2006-2007+, expanding).
Backward-in-time robustness test. ESPN neutral flags are sparser before 2011 (6% vs 11%)."""
import numpy as np
import pandas as pd
from apex import experiment
from apex.metrics import log_loss
from labs.basketball import common as C
from labs.basketball.exp_ncaam import frame, FULL
from labs.basketball.tune import eligible
from labs.basketball.phase3.ncaam import data as D, kf, elo2, heads as H, signals

RUN = "uv run python -m labs.basketball.phase3.ncaam.run_holdout"


def main():
    g = pd.read_parquet(D.P3 / "ncaam_games_2005_2027.parquet")
    g = g[g.season <= 2010].sort_values(["tip", "game_id"]).reset_index(drop=True)
    g["eligible"] = eligible(g, "ncaam")
    g["margin"] = g.home_score - g.away_score
    g["conf"] = g.conference_competition.fillna(False).astype(int)
    g["neutral_i"] = g.neutral.astype(int)
    g["y"] = (g.margin > 0).astype(float)
    g["gid"] = np.arange(len(g))
    r_kf = kf.run(g, signals.best("kf"))
    r_el = elo2.run(g, signals.best("elo"))
    out = {}
    for tag, r, mu in (("kf", r_kf, r_kf.mu), ("elo", r_el, r_el.elo / 25.0)):
        d = g[["gid", "game_id", "season", "date_et", "completed", "eligible", "margin", "y", "neutral_i", "conf"]].join(r[["gp_h", "gp_a"]])
        d["mu"] = mu
        d["v"] = r_kf.v if tag == "kf" else 0.0
        d = d[d.completed & d.eligible & (d.season >= 2006)]
        out[tag] = (d, H.walk_forward(d, lambda: H.Head("gauss"), [2008, 2009, 2010], first_train=2006),
                    H.walk_forward(d, lambda: H.Head("t", het=["gap", "early", "neutral", "conf"] + (["sv"] if tag == "kf" else [])), [2008, 2009, 2010], first_train=2006))
    # Phase I logit refit in window
    C.load = lambda sport: g.drop(columns=["eligible", "margin", "conf", "neutral_i", "y", "gid"]).copy()
    pf = frame()
    split = {"train": (2006, 2007), "val": (2008, 2008), "test": (2009, 2010)}
    w = C.walk_forward(pf, {"logit_full": (C.logit, FULL)}, "home_win", split, False, binary=True, first_train=2006)
    d_kf = out["kf"][0]
    ev = d_kf[d_kf.season >= 2008]
    res = pd.DataFrame({"event_id": ev.game_id.astype(int).astype(str).values, "event_time": g.loc[ev.index, "tip"].values,
                        "season": ev.season.values, "split": np.where(ev.season.values == 2008, "val", "test"), "y": ev.y.values})
    res["p__kf_G0"] = out["kf"][1].loc[ev.index, "p"].values
    res["p__elo_tuned_G0"] = out["elo"][1].loc[ev.index, "p"].values
    pw = w.set_index("event_id")["p__logit_full"]
    res["p__phase1_logit_full"] = pw.reindex(res.event_id).values
    res = res.dropna()
    res["split"] = "test"       # whole 2008-2010 window is the single-look holdout
    for c in ("kf_G0", "elo_tuned_G0", "phase1_logit_full"):
        print(c, log_loss(res.y.to_numpy(float), res["p__" + c].to_numpy(float)), len(res))
    res.to_parquet(D.P3 / "holdout_preds.parquet", index=False)
    m = {"id": "BB-E57", "agent": "basketball", "phase": 3, "workstream": "bb_ncaam", "sport": "ncaam",
         "title": "NCAAM out-of-era holdout 2008-2010 (single look): frozen filter vs tuned Elo vs Phase I logit",
         "hypothesis_ids": ["BB-H57"], "task": "binary",
         "dataset": {"sources": ["sportsdataverse-data ESPN-derived NCAAM 2005-2010 (CC-BY-4.0), never modelled before"],
                     "n_train": None, "n_val": 0, "n_test": int(len(res)), "train_period": "2006-2007 expanding (heads, Phase I logit)",
                     "val_period": "none", "test_period": "2008-2010", "population": "both teams >=15 games previous season"},
         "models": {c: {"description": c, "params": {}, "complexity": 5} for c in ("kf_G0", "elo_tuned_G0", "phase1_logit_full")},
         "baseline": "elo_tuned_G0", "primary": "kf_G0", "status": "Preliminary",
         "interpretation": "Backward-in-time robustness of the frozen specification; second baseline phase1_logit_full in the same file.",
         "weaknesses": "Hyper-parameters selected on 2017-22 (later era); short in-window training; sparser neutral flags and possession data pre-2011; not prospective.",
         "next_action": "none", "run_command": RUN, "n_variants_tried": 669, "selection_data": "seasons 2017-2022; holdout looked at once"}
    experiment.save(m, res[["event_id", "event_time", "season", "split", "y", "p__kf_G0", "p__elo_tuned_G0", "p__phase1_logit_full"]])
    print("saved E57")


if __name__ == "__main__":
    main()
