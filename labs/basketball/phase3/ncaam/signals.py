"""Run each rating engine once over all seasons (state never sees tuning on 2023+; parameters come from tune_*.json
selected on seasons <= 2022) and cache the pre-game signals."""
import json
import sys
import pandas as pd
from labs.basketball.phase3.ncaam import data as D, kf, kfp, elo2


def best(name):
    t = json.loads((D.P3 / f"tune_{name}.json").read_text())
    return min(t, key=lambda r: r["obj"])["params"]


def build(name, params=None, tag=None, g=None, until=None):
    g = D.games() if g is None else g
    mod = {"kf": kf, "kfp": kfp, "elo": elo2}[name]
    P = params if params is not None else best(name)
    r = mod.run(g, P, until_season=until)
    tag = tag or name
    keep = ["gid", "game_id", "season", "date_et", "tip", "home_id", "away_id", "neutral_i", "hc", "conf", "completed",
            "eligible", "margin", "total", "y", "poss", "home_score", "away_score", "home_conference_id", "away_conference_id"]
    out = g[keep].join(r)
    out.to_parquet(D.P3 / f"sig_{tag}.parquet", index=False)
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        build(n)
        print("built", n)
