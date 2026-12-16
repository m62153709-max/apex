"""Collect TheSportsDB NBA days over a window and print parity against cached ESPN scoreboards.
Usage: uv run python -m labs.basketball.phase4.sources.replay_results 2026-12-05 2026-12-15   (1 request per day, 3 s apart)"""
import json
import sys

import pandas as pd

from apex import RAW, PROCESSED
from . import thesportsdb as T


def run(lo, hi, st="20261216T0000Z"):
    days = pd.date_range(lo, hi).strftime("%Y-%m-%d")
    new = pd.concat([T.parse_day(T.fetch_day(d, "nba", st)) for d in days], ignore_index=True)
    old = T.espn_cached(RAW / "nba" / "scoreboard")
    old = old[(old.start_utc >= pd.Timestamp(lo, tz="UTC")) & (old.start_utc < pd.Timestamp(hi, tz="UTC") + pd.Timedelta(days=1))]
    res = T.parity(new, old)
    out = PROCESSED / "basketball_p4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tsdb_vs_espn_parity.json").write_text(json.dumps({"window": [lo, hi], **res}, indent=1))
    return res


if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2]))
