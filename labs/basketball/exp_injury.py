"""BB-E08 NBA win probability with the pre-game official injury report (2019+ only)."""
import sys
from apex import experiment
from labs.basketball import common as C
from labs.basketball.exp_nba import describe, rating_probs

SPLIT = {"train": (2020, 2021), "val": (2022, 2022), "test": (2023, 2027)}


def main(val_only=False):
    g = C.nba_model_frame()
    g["home_win"] = (g.margin > 0).astype(int)
    specs = {"logit_full": (C.logit, C.FULL), "logit_full_plus_injury": (C.logit, C.FULL + ["inj_diff"]),
             "ORACLE_upper_bound_not_a_forecast": (C.logit, C.FULL + ["oracle_diff"])}
    df = rating_probs(g, C.walk_forward(g, specs, "home_win", SPLIT, val_only, binary=True))
    C.quick_val(df, True)
    if val_only:
        return
    models = describe([c[3:] for c in df if c.startswith("p__")])
    models["logit_full_plus_injury"] = {"description": "logit_full + injury-report expected availability "
                                        "(report >= 60 min before tip)", "params": {}, "complexity": 7}
    experiment.save({
        "id": "BB-E08", "agent": "basketball", "sport": "nba", "title": "NBA win probability with injury reports",
        "hypothesis_ids": ["BB-H10", "BB-H11"], "task": "binary",
        "dataset": {**C.dataset_meta("nba", df, SPLIT, "NBA games, models trained on 2020+ only"),
                    "sources": C.SOURCES["nba"] + ["sportsdataverse nba_stats_injury_report (official NBA reports)"]},
        "models": models, "baseline": "logit_full", "primary": "logit_full_plus_injury", "status": "Preliminary",
        "interpretation": "Incremental value of the official pre-game injury report over the lagged proxy.",
        "weaknesses": "Report timestamps come from the scraped archive; name matching is exact after normalisation; "
                      "status-to-probability weights are fixed assumptions; short training window. A handful of 2026-27 report rows carry date-only timestamps (checked after test). "
                      "The ORACLE column is coarse and not a strict upper bound.",
        "next_action": "Independent audit of report timestamps; lineup-level player ratings.",
        "run_command": "uv run python -m labs.basketball.exp_injury",
        "ablations": [{"added": "injury report", "model": "logit_full_plus_injury", "note": "vs logit_full"},
                      {"added": "who actually played (oracle)", "model": "ORACLE_upper_bound_not_a_forecast",
                       "note": "upper bound only"}]}, df.drop(columns="game_id"))


if __name__ == "__main__":
    main("--val-only" in sys.argv)
