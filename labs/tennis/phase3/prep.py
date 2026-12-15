"""Arrays for the Phase III rating filters (one row per match, chronological, same order as labs.tennis.phase2.model.matches)."""
import re

import numpy as np
import pandas as pd

from labs.tennis import common as C
from labs.tennis.phase2.model import game_share

SURF = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}


def retired_loser(score):
    return bool(re.search(r"RET|ABD|DEF|UNP|ABN", str(score), re.I))


def arrays(d: pd.DataFrame) -> dict:
    """d: match frame from common.load (or an old-era equivalent) with w, l, surface, best_of, date, score, ranks, ages."""
    ids = {}
    for p in pd.unique(np.concatenate([d.w.to_numpy(), d.l.to_numpy()])):
        ids[p] = len(ids)
    rk = lambda x: np.where(np.isfinite(x), x, 250.0).clip(1, 2000)
    out = {
        "n": len(d), "nplayers": len(ids),
        "w": d.w.map(ids).to_numpy(), "l": d.l.map(ids).to_numpy(),
        "surf": d.surface.map(SURF).to_numpy(), "bo5": (d.best_of == 5).to_numpy(),
        "day": np.array([x.toordinal() for x in d.date]),
        "share": np.array([game_share(s) for s in d.score]),
        "ret": np.array([retired_loser(s) for s in d.score]),
        "rank_w": rk(d.winner_rank.to_numpy(float)), "rank_l": rk(d.loser_rank.to_numpy(float)),
        "age_w": np.where(np.isfinite(d.winner_age.to_numpy(float)), d.winner_age.to_numpy(float), 26.0),
        "age_l": np.where(np.isfinite(d.loser_age.to_numpy(float)), d.loser_age.to_numpy(float), 26.0),
        "season": d.season.to_numpy(),
        "a_is_w": (d.w < d.l).to_numpy(),  # player A = alphabetically first = winner?
    }
    return out


def old_matches(tour: str, years=range(1991, 2000)) -> pd.DataFrame:
    """Pre-2000 archive seasons (never used before Phase III), same cleaning as common.load."""
    from apex import RAW
    frames = [pd.read_csv(RAW / "tennis" / "pre2000" / f"{tour}_matches_{y}.csv", low_memory=False) for y in years]
    d = pd.concat(frames, ignore_index=True)
    d = d[d["winner_name"].notna() & d["loser_name"].notna() & d["score"].notna()]
    d = d[~d["score"].astype(str).str.contains(r"W/O|Walk", case=False, regex=True)]
    d["w"], d["l"] = d["winner_name"].map(C.norm), d["loser_name"].map(C.norm)
    d["date"] = pd.to_datetime(d["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    d["rorder"] = d["round"].map(C.ROUND_ORDER).fillna(0).astype(int)
    d["surface"] = d["surface"].where(d["surface"].isin(C.SURFACES), "Hard")
    d["best_of"] = np.where(d["best_of"] == 5, 5, 3)
    d = d.drop_duplicates(["tourney_id", "date", "round", "w", "l", "score"])
    d = d.sort_values(["date", "rorder", "tourney_id", "match_num"], kind="stable").reset_index(drop=True)
    d["season"] = (d["date"] + pd.Timedelta(days=7)).dt.year
    d["tourney_level"] = d["tourney_level"].astype(str)
    return d[d.w != d.l].reset_index(drop=True)
