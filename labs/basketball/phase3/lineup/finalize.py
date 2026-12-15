"""Freeze primaries on validation, evaluate test once, save BB-E39 (oracle minutes), E40 (win), E41 (margin), E43 (dynamic ablation),
E44 (hierarchical/box-prior ablation), E45 (roster-change subsets). Reads walk_*.parquet written by exp_team3."""
import json

import numpy as np
import pandas as pd

from apex import experiment
from labs.basketball.phase2.exp_player import SOURCES
from labs.basketball.phase3.lineup import exp_team3 as X
from labs.basketball.phase3.lineup import gamefeat as GF
from labs.basketball.phase3.lineup.stints import OUT

CHALL = ["ridge_net_inj", "bpm_net_inj", "kalman_net_inj", "kalman_bpmnew_net_inj", "ridge_static_net_inj", "ridge_od_inj", "bpm_od_inj", "bpm_net_wowy_inj"]
NVAR = {"win": 21, "margin": 21}
DESC = {
    "full": "Phase I team baseline (MoV Elo, efficiency, rest, travel, form)",
    "full_plus_injury": "full + injury-report value adjustment (BB-E08 form)",
    "wowy_injury_E17": "Phase II BB-E17/E18 primary: full + WOWY roster strength (minutes-share ridge, box prior) + inj_diff",
    "ridge_net_inj": "full + expected-minutes-weighted ridge RAPM (hl 24m, lam 3000) net + inj_diff",
    "ridge_static_net_inj": "same with no time decay (lam 3000)",
    "bpm_net_inj": "full + box-prior hierarchical RAPM (empirical-Bayes prior mean from box rates/position/experience) + inj_diff",
    "kalman_net_inj": "full + mean-field Kalman random-walk RAPM + inj_diff (aging drift and injury-return inflation selected = 0)",
    "kalman_bpmnew_net_inj": "Kalman RAPM with box-prior initial mean for new players + inj_diff",
    "ridge_od_inj": "ridge RAPM offence and defence entered separately", "bpm_od_inj": "box-prior RAPM offence/defence separately",
    "bpm_net_wowy_inj": "box-prior RAPM + WOWY together", "ridge_net_noinj": "ridge RAPM without inj_diff"}


def best_wowy(vals):
    k = {n: v for n, v in vals.items() if n.startswith("wowy_") and n.endswith("_inj")}
    return min(k, key=k.get)


def verdict(c, mde):
    lo, hi = c["ci95"]
    return "Rejected" if c["mean"] > 0 and lo > 0 else "Preliminary" if hi < 0 and -c["mean"] >= mde else "Inconclusive"


def save(exp_id, tag, kind, df, vals, extra_weak="", subset=None, title=None, hyp=("BB-H-LU1",), note=""):
    binary = kind == "win"
    prim = min(CHALL, key=lambda n: vals[n])
    base = best_wowy(vals)
    mde = X.MDE[kind]
    cmp_ = {n: X.contrast(df, prim, n, binary) for n in ("wowy_injury_E17", base, "full_plus_injury", "full")}
    status = verdict(cmp_[base], mde)
    abl = {n: X.contrast(df, n, base, binary) for n in CHALL}
    names = [c.split("__", 1)[1] for c in df.columns if c.startswith(("p__", "mu__"))]
    keep = ["event_id", "event_time", "season", "split", "y"] + [c for c in df.columns if c.split("__", 1)[-1] in names and "__" in c]
    d = df[keep]
    if subset is not None:
        d = d[subset]
    models = {n: {"description": DESC.get(n, "WOWY ridge variant (lam_halflife_priorscale in name), + inj_diff"), "params": {}, "complexity": 6} for n in names}
    experiment.save({
        "id": exp_id, "agent": "basketball", "sport": "nba", "phase": 3, "title": title or f"NBA team {kind}: stint-based RAPM roster strength vs WOWY roster-aware",
        "hypothesis_ids": list(hyp), "task": "binary" if binary else "continuous",
        "dataset": {"sources": SOURCES + ["sportsdataverse-data espn_nba_pbp (ESPN-derived play by play, CC-BY-4.0) reconstructed into 5v5 stints"],
                    "n_train": None, "n_val": int((d.split == "val").sum()), "n_test": int((d.split == "test").sum()),
                    "train_period": "2019 onward, walk-forward", "val_period": "2022-2024", "test_period": "2025-2027 (previously examined seasons)",
                    "population": "all NBA games with Phase II information at the 1h cutoff"},
        "models": models, "baseline": base, "primary": prim, "status": status,
        "interpretation": f"Primary {prim} minus best-validation WOWY baseline {base}: {cmp_[base]['mean']:+.5f} [{cmp_[base]['ci95'][0]:+.5f}, {cmp_[base]['ci95'][1]:+.5f}] "
                          f"(min effect {mde}); vs Phase II E17/E18 primary {cmp_['wowy_injury_E17']['mean']:+.5f} [{cmp_['wowy_injury_E17']['ci95'][0]:+.5f}, {cmp_['wowy_injury_E17']['ci95'][1]:+.5f}]; "
                          f"vs injury adjustment {cmp_['full_plus_injury']['mean']:+.5f}; vs no roster {cmp_['full']['mean']:+.5f}. " + note,
        "weaknesses": "Test seasons 2025-2027 already examined in Phase I/II. n_variants_tried=%d (game-level validation looks: 9 WOWY, 8 RAPM variants, ablations) plus stint-level grid "
                      "(13 ridge, 4 box-prior, ~20 Kalman configs) on 2021-10..2024-07; selection_data = validation 2022-2024 (game level), stint holdout (hyper-parameters). "
                      "Stints from 2018-2020 only about 72%% of games usable (2016-2017 unusable). RAPM not causal; minutes from Phase II model. Holm over 3 primaries applied in report. " % NVAR[kind] + extra_weak,
        "next_action": "Independent audit; prospective proposal only if the gain survives (see report).",
        "run_command": X.RUN, "n_variants_tried": NVAR[kind], "selection_data": "validation 2022-2024 game level; stint-level rolling origin 2021-10..2024-07",
        "ablations": [{"added": f"{n} vs {base}", "model": n, "note": f"delta {abl[n]['mean']:+.5f} [{abl[n]['ci95'][0]:+.5f},{abl[n]['ci95'][1]:+.5f}]"} for n in CHALL]}, d)
    print(exp_id, status, prim, base, {k: (round(v["mean"], 5), [round(x, 5) for x in v["ci95"]]) for k, v in cmp_.items()})
    return prim, base, cmp_, abl


if __name__ == "__main__":
    out = {}
    for tag, ids in (("pre", {"win": "BB-E40", "margin": "BB-E41"}), ("oracle", {"margin": "BB-E39"})):
        for kind, eid in ids.items():
            df = pd.read_parquet(OUT / f"walk_{tag}_{kind}.parquet")
            vals = json.loads((OUT / f"val_{tag}_{kind}.json").read_text())
            t = None
            if tag == "oracle":
                t = "NBA team margin with actual (oracle) minutes: rating quality isolated from minutes uncertainty"
            prim, base, cmp_, abl = save(eid, tag, kind, df, vals, title=t, note="(oracle minutes)" if tag == "oracle" else "")
            out[eid] = {"primary": prim, "baseline": base, "cmp": cmp_, "ablation_vs_baseline": abl}
    (OUT / "final_results.json").write_text(json.dumps(out, indent=1, default=float))
