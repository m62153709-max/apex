"""Pre-2011 NCAAM games (seasons 2005-2010), built with the Phase I build_games code on newly fetched, never-before-used
files. Combined with the Phase I table so rating engines can warm up from 2005. Seasons 2008-2010 are the untouched
holdout (2005-2007 warm-up; 2006-2007 also serve as the first eligibility seasons)."""
import json
import pandas as pd
from labs.basketball import build as B
from labs.basketball.phase3.ncaam import data as D


def build():
    issues = {}
    old = B.build_games("ncaam", range(2005, 2011), issues)
    new = pd.read_parquet(B.OUT / "ncaam_games.parquet")
    cols = [c for c in new.columns if c in old.columns]
    allg = pd.concat([old[cols], new], ignore_index=True)
    allg = allg.sort_values(["tip", "game_id"]).reset_index(drop=True)
    allg.to_parquet(D.P3 / "ncaam_games_2005_2027.parquet", index=False)
    (D.P3 / "holdout_validation.json").write_text(json.dumps(issues["ncaam"], indent=1, default=str))
    return old, allg


if __name__ == "__main__":
    old, allg = build()
    print(len(old), old.completed.sum(), old.groupby("season").size().to_dict())
    print(old[["h_score", "poss"]].notna().mean().to_dict(), old.home_conference_id.notna().mean(), old.neutral.mean())
    print(json.dumps(json.load(open(D.P3 / "holdout_validation.json")), indent=0)[:800])
