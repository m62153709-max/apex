"""BB-E42: possession-based total points: E[total] = pace x (offence_h - defence_a + offence_a - defence_h)/100 on top of the BB-E03 ridge,
with minutes-weighted RAPM roster strength, vs BB-E03 ridge and an injury-aware baseline (Phase II box-score roster sums)."""
import json
import numpy as np
import pandas as pd

from labs.basketball import common as C
from labs.basketball.phase2 import roster as RO
from labs.basketball.phase3.lineup import exp_team3 as X, gamefeat as GF, finalize as FZ
from labs.basketball.phase2.exp_team import walk
from labs.basketball.phase3.lineup.stints import OUT


def main():
    gf, f, tfs, D = X.build_features(False)
    tf0 = pd.read_parquet(OUT / "tf_wowy_default.parquet")
    h = gf[["game_id", "home_id"]].merge(tf0, left_on=["game_id", "home_id"], right_on=["game_id", "team_id"], how="left")
    a = gf[["game_id", "away_id"]].merge(tf0, left_on=["game_id", "away_id"], right_on=["game_id", "team_id"], how="left")
    boxc = ["pts_lvl", "reb_lvl", "ast_lvl", "fg3m_lvl", "use_lvl", "gs_lvl", "short_min"]
    for c in boxc:
        gf["tot_" + c] = np.nan_to_num(h[c].to_numpy(float) + a[c].to_numpy(float))
    for m in ("ridge", "bpm", "kalman"):
        tf = tfs[m]
        for side, key in (("h", "home_id"), ("a", "away_id")):
            x = gf[["game_id", key]].merge(tf, left_on=["game_id", key], right_on=["game_id", "team_id"], how="left")
            gf[f"{m}_off_{side}"], gf[f"{m}_def_{side}"] = x[f"{m}_off_lvl"].to_numpy(float), x[f"{m}_def_lvl"].to_numpy(float)
        gf[f"{m}_poss_adj"] = np.nan_to_num(gf.eff_pace * ((gf[f"{m}_off_h"] - gf[f"{m}_def_a"]) + (gf[f"{m}_off_a"] - gf[f"{m}_def_h"])) / 100.0)
        gf[f"{m}_strength_sum"] = np.nan_to_num(gf[f"{m}_off_h"] + gf[f"{m}_off_a"] - gf[f"{m}_def_h"] - gf[f"{m}_def_a"])
    box = ["tot_" + c for c in boxc]
    specs = {"ridge_E03": C.TOTAL_FEATURES, "ridge_injury_box": C.TOTAL_FEATURES + box}
    for m in ("ridge", "bpm", "kalman"):
        specs[f"poss_{m}"] = C.TOTAL_FEATURES + box + [f"{m}_poss_adj", f"{m}_strength_sum"]
    df = walk(gf, specs, "total", False)
    vals = {n: X.val_loss(df, n, False) for n in specs}
    print("VAL total", {k: round(v, 5) for k, v in vals.items()}, flush=True)
    prim = min([n for n in specs if n.startswith("poss_")], key=vals.get)
    base = "ridge_injury_box"
    cmp_ = {n: X.contrast(df, prim, n, False) for n in ("ridge_injury_box", "ridge_E03")}
    status = FZ.verdict(cmp_[base], X.MDE["total"])
    from apex import experiment
    from labs.basketball.phase2.exp_player import SOURCES
    d = df
    experiment.save({
        "id": "BB-E42", "agent": "basketball", "sport": "nba", "phase": 3, "title": "NBA total points: possession-based RAPM roster strength vs injury-aware ridge",
        "hypothesis_ids": ["BB-H-LU4"], "task": "continuous",
        "dataset": {"sources": SOURCES + ["sportsdataverse-data espn_nba_pbp stints"], "n_train": None, "n_val": int((d.split == "val").sum()),
                    "n_test": int((d.split == "test").sum()), "train_period": "2019 onward, walk-forward", "val_period": "2022-2024", "test_period": "2025-2027 (previously examined)", "population": "all NBA games"},
        "models": {n: {"description": "ridge on BB-E03 total features" + (" + box-score roster sums (injury aware)" if n != "ridge_E03" else "") + (" + pace x RAPM off/def" if n.startswith("poss_") else ""), "params": {}, "complexity": 6} for n in specs},
        "baseline": base, "primary": prim, "status": status,
        "interpretation": f"{prim} minus {base}: {cmp_[base]['mean']:+.5f} [{cmp_[base]['ci95'][0]:+.5f}, {cmp_[base]['ci95'][1]:+.5f}] (min 0.03); vs BB-E03 ridge {cmp_['ridge_E03']['mean']:+.5f} [{cmp_['ridge_E03']['ci95'][0]:+.5f}, {cmp_['ridge_E03']['ci95'][1]:+.5f}].",
        "weaknesses": "Previously examined test seasons; n_variants_tried=5; selection on validation 2022-2024; lineup pace effects not modelled (team pace from rolling efficiency features).",
        "next_action": "Audit if any gain.", "run_command": "uv run python -m labs.basketball.phase3.lineup.exp_total", "n_variants_tried": 5,
        "selection_data": "validation 2022-2024"}, d)
    print("BB-E42", status, prim, {k: (round(v["mean"], 5), [round(x, 5) for x in v["ci95"]]) for k, v in cmp_.items()})
    json.dump({"val": vals, "cmp": cmp_, "primary": prim}, open(OUT / "total_results.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
