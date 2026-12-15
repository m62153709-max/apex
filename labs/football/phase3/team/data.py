"""Phase III NFL team workstream: data loading. Reads data/raw only; caches to data/processed/football_p3/."""
import numpy as np
import pandas as pd

from apex import PROCESSED, RAW
from labs.football import features as F
from labs.football.phase2 import common as C

OUT = PROCESSED / "football_p3"
OUT.mkdir(parents=True, exist_ok=True)
OLD = {"OAK": "LV", "SD": "LAC", "STL": "LA", "SL": "LA"}
TRAIN, VAL, TEST = list(range(2006, 2018)), [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025, 2026]
PRE = [1999, 2000, 2001, 2002, 2003, 2004, 2005]   # never used by Phase I/II (they start in 2006)


def games(since=1999):
    g = pd.read_csv(RAW / "nfl" / "games.csv")
    g = g[g.season >= since].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(OLD)
    # market columns are deliberately dropped: they are never features or targets here
    g = g.drop(columns=[c for c in g.columns if "moneyline" in c or "spread" in c or "total_line" in c or "odds" in c])
    g = C.with_kick(g.assign(gametime=g.gametime.fillna("13:00")))
    g = g.sort_values(["kick", "game_id"]).reset_index(drop=True)
    g["played"] = g.home_score.notna()
    g["neutral"] = (g.location == "Neutral").astype(int)
    return g


def draft_pick():
    p = C.players_table()
    return dict(zip(p.gsis_id, p.draft_pick))


def team_game_pbp():
    """Per (game, offence): pass / rush EPA sums, counts, sacks, qb hits.  2006+ only."""
    f = OUT / "team_game_pbp.parquet"
    if f.exists():
        return pd.read_parquet(f)
    cols = ["game_id", "posteam", "epa", "pass", "rush", "sack", "qb_hit", "qb_dropback"]
    out = []
    for y in range(2006, 2027):
        p = pd.read_parquet(F.path("pbp", f"play_by_play_{y}.parquet"), columns=cols)
        p["posteam"] = p.posteam.replace(OLD)
        s = p[((p["pass"] == 1) | (p["rush"] == 1)) & p.epa.notna() & p.posteam.notna()].copy()
        s["pe"] = np.where(s["pass"] == 1, s.epa, 0.0)
        s["re"] = np.where(s["rush"] == 1, s.epa, 0.0)
        out.append(s.groupby(["game_id", "posteam"]).agg(
            epa_sum=("epa", "sum"), pass_epa=("pe", "sum"), rush_epa=("re", "sum"), plays=("epa", "size"),
            dropbacks=("qb_dropback", "sum"), sacks=("sack", "sum"), qb_hits=("qb_hit", "sum")).reset_index())
    d = pd.concat(out, ignore_index=True)
    d.to_parquet(f)
    return d
