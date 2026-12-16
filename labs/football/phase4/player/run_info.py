"""Compute (and cache) CRPS arrays for all information / opponent variants.
uv run python -m apex.resources run --name nfl_p4_info -- uv run python -m labs.football.phase4.player.run_info
Resume-safe: each (variant, stat, split) is cached in data/processed/football_p4/preds/."""
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from labs.football.phase4.player import ctxbase as X, variants as V, common4 as C

PRIMARY = ["ctx", "phase3_tuned", "opp_raw", "opp_shrunk", "opp_shrunk_pos"]
ABL = ["drop_script", "drop_weather", "drop_qb", "drop_status", "drop_role", "drop_absence", "drop_rest", "drop_ctxvol",
       "oracle_absence", "oracle_script", "noisy_weather"]

if __name__ == "__main__":
    cx = X.Ctx()
    t = time.time()
    jobs = [(v, st, "test") for v in PRIMARY for st in C.STATS] + [(v, st, "val") for v in ["ctx", "phase3_tuned"] for st in C.STATS] \
        + [(v, st, sp) for sp in ("test", "val") for v in ABL for st in C.STATS]
    for v, st, sp in jobs:
        V.crps_variant(cx, v, st, sp, keepq=(v in PRIMARY and sp == "test"))
        print(v, st, sp, round(time.time() - t), flush=True)
