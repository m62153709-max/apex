"""Structure ablations of the margin filter (same tuned parameters, one component removed each), cached as signals."""
import sys
import pandas as pd
from labs.basketball.phase3.ncaam import data as D, kf, signals

ABL = {"kf_noconf": {"no_conf": 1}, "kf_static": {"q": 0.0, "q_h": 0.0}, "kf_noclip": {"clip": 1e3}, "kf_hfix": {"q_h": 0.0},
       "kf_homog": {"sig_gap": 0.0}}
if __name__ == "__main__":
    g = D.games()
    P = signals.best("kf")
    keep = ["gid", "game_id", "season", "date_et", "tip", "home_id", "away_id", "neutral_i", "hc", "conf", "completed", "eligible",
            "margin", "total", "y", "poss", "home_score", "away_score"]
    for k, o in ABL.items():
        r = kf.run(g, {**P, **o})
        g[keep].join(r).to_parquet(D.P3 / f"sig_{k}.parquet", index=False)
        print(k, flush=True)
