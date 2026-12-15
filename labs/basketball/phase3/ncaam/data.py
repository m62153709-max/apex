"""Shared NCAAM Phase III data access. Reuses the Phase I processed table (data/processed/basketball/ncaam_games.parquet)
and the Phase I eligibility rule. Every game carries tip, ET date, neutral flag, conference ids, scores, possessions."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from apex import PROCESSED
from labs.basketball.common import EVAL_CUTOFF
from labs.basketball.tune import load, eligible

P3 = PROCESSED / "basketball_p3" / "ncaam"
P3.mkdir(parents=True, exist_ok=True)
SPLIT = {"train": (2013, 2019), "val": (2020, 2022), "test": (2023, 2027)}   # = Phase I NCAAM split
TUNE_FROM = 2017                                                              # rolling-origin selection seasons 2017..2022


def games(cutoff=EVAL_CUTOFF):
    g = load("ncaam")
    if cutoff:
        g.loc[g.tip > pd.Timestamp(cutoff), "completed"] = False
    g["eligible"] = eligible(g, "ncaam")
    g["margin"] = g.home_score - g.away_score
    g["total"] = g.home_score + g.away_score
    g["conf"] = g.conference_competition.fillna(False).astype(int)
    g["neutral_i"] = g.neutral.astype(int)
    g["hc"] = 1 - g.neutral_i
    g["y"] = (g.margin > 0).astype(float)
    g["gid"] = np.arange(len(g))
    return g
