"""Attach shot-level components (FGA, FGM, FTA, FTM) to the Phase II research frame. Saves one parquet."""
import pandas as pd
from labs.basketball.phase2 import research as R, data as D

OUT = D.OUT.parent.parent / "basketball_p3" / "perf"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g, p, inj = R.base_data()
    cols = ["game_id", "athlete_id", "field_goals_attempted", "field_goals_made", "free_throws_attempted",
            "free_throws_made", "turnovers", "fg3a", "fg3m"]
    p[cols].to_parquet(OUT / "shots.parquet", index=False)
    print(p.shape)


if __name__ == "__main__":
    main()
