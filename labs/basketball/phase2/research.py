"""Shared research dataset: frames at injury cutoffs H = 1, 6, 24 hours, using data known at EVAL_CUTOFF."""
import pandas as pd

from apex import PROCESSED
from labs.basketball.phase2 import data as D, models as M, pipeline as P

EVAL_CUTOFF = pd.Timestamp("2026-12-14T06:00Z")
OUT = D.OUT
SEASONS_VAL, SEASONS_TEST = [2023, 2024], [2025, 2026, 2027]


def base_data():
    g = D.games("nba")
    g.loc[g.tip > EVAL_CUTOFF, "completed"] = False
    g = g[g.completed | (g.status_type_name == "STATUS_SCHEDULED")].reset_index(drop=True)
    g = g[g.tip <= EVAL_CUTOFF].reset_index(drop=True)
    p = D.players(g)
    inj, _ = D.injuries(g)
    inj = inj[inj.report_utc <= EVAL_CUTOFF]
    return g, p, inj


def frame_at(hours, data=None):
    """Cached feature frame (rows 2015+) for one injury cutoff."""
    path = OUT / f"research_frame_h{hours}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    g, p, inj = data or base_data()
    f = P.frame(g, p, P.status_for(inj, g, hours), first_season=2015)
    OUT.mkdir(parents=True, exist_ok=True)
    f.to_parquet(path, index=False)
    return f


if __name__ == "__main__":
    for old in OUT.glob("season_tables_*.pkl"):  # exp_player checkpoints of an earlier build
        old.unlink()
    data = base_data()
    for h in (1, 6, 24):
        (OUT / f"research_frame_h{h}.parquet").unlink(missing_ok=True)
        f = frame_at(h, data)
        print(h, f.shape, f.groupby("season").submitted.mean().round(2).to_dict())
