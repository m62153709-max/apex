"""Re-run the Phase II headline experiments that depend on suspended-game handling on the corrected tables.
MLB-E08 -> E20, E15 -> E21, E16 -> E22, E19 -> E23, E17 -> E24 (E09-E14 are computed by the same script but not saved).
Usage: uv run python -m labs.baseball.phase3.rerun_corrected pamodel|players|team"""
import sys

from apex import PROCESSED, experiment
from labs.baseball.phase2 import data as D
from labs.baseball.phase3 import corrected

NEW = {"MLB-E08": "MLB-E20", "MLB-E15": "MLB-E21", "MLB-E16": "MLB-E22", "MLB-E19": "MLB-E23", "MLB-E17": "MLB-E24"}
_save = experiment.save


def save(meta, preds):
    if meta["id"] not in NEW:
        print("skip save", meta["id"], flush=True)
        return
    old = meta["id"]
    meta = {**meta, "id": NEW[old], "phase": 3, "rerun_of": old, "n_variants_tried": 0,
            "selection_data": "validation 2022-2023 only (as Phase II); configuration unchanged",
            "interpretation": meta["interpretation"] + f" Phase III rerun of {old} on suspended-game-corrected tables.",
            "run_command": f"uv run python -m labs.baseball.phase3.rerun_corrected {sys.argv[1]}"}
    _save(meta, preds)
    print("saved", meta["id"], flush=True)


def main(stage):
    D.OUT2 = PROCESSED / "mlb_p3"
    corrected.install()
    import xgboost as xgb
    _tr = xgb.train
    xgb.train = lambda params, *a, **k: _tr({**params, "nthread": 1}, *a, **k)  # machine is shared: 1 thread
    experiment.save = save
    if stage == "pamodel":
        from labs.baseball.phase2 import pamodel as m
    elif stage == "players":
        from labs.baseball.phase2 import players as m
    else:
        from labs.baseball.phase2 import team as m
    m.main()


if __name__ == "__main__":
    main(sys.argv[1])
