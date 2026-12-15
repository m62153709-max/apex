"""Corrected Phase III game / plate-appearance / batting tables (suspended-game leakage fix).

Problem: Retrosheet keys a suspended-then-resumed game to its ORIGINAL date although part of it was played on the
resumption date (36 of 27,619 regular-season games, `gameinfo.suspend` = resumption date). Phase II workload,
participation and team-history features update at the original date, so a feature for a game inside the window
(original, resumption) could see outcomes that happen later.

Fix (exclusion): the plays file has no per-segment dates, so the two segments cannot be separated. Every table
here drops the suspended game ids entirely: they are neither history (features) nor targets (labels). The
conservative cost is 36 games of history. Statcast pitches are keyed by their real play date already (the resumed
part has its own game_pk and date), so statcast_daily needs no change.

`true_date(gid)` gives the date a game's information is complete (resumption date for suspended games); the
regression test uses it to prove no feature depends on events after the query day.
"""
import contextlib

import numpy as np
import pandas as pd

from labs.baseball import common
from labs.baseball.phase2 import data as D
from labs.baseball.phase2 import participation as P


@contextlib.contextmanager
def years(lo, hi):
    """Restrict the Phase II loaders to seasons lo..hi (used by tests)."""
    old = (common.YEARS, D.YEARS, P.YEARS)
    common.YEARS = D.YEARS = P.YEARS = range(lo, hi + 1)
    try:
        yield
    finally:
        common.YEARS, D.YEARS, P.YEARS = old


def suspended():
    """DataFrame gid, date (original), resume (date the game was completed) for every suspended game."""
    g = common.gameinfo()
    s = g[g.suspend.notna()][["gid", "date", "suspend"]].copy()
    s["resume"] = pd.to_datetime(s.suspend.astype(int).astype(str), format="%Y%m%d")
    return s.drop(columns="suspend").reset_index(drop=True)


def true_date(gids, dates):
    """Date at which each game's outcome information is complete."""
    s = suspended().set_index("gid").resume
    gids = pd.Series(np.asarray(gids, dtype=object))
    d = pd.Series(pd.to_datetime(pd.Series(np.asarray(dates)).astype(str), format="%Y%m%d")
                  if np.issubdtype(np.asarray(dates).dtype, np.integer) else pd.to_datetime(pd.Series(dates)))
    return d.where(~gids.isin(s.index), gids.map(s)).to_numpy()


_ORIG = (D.plate_appearances, D.batting, D.games)


def plate_appearances():
    pa = _ORIG[0]()
    bad = set(suspended().gid)
    return pa[~pa.gid.isin(bad)].reset_index(drop=True)


def batting():
    b = _ORIG[1]()
    return b[~b.gid.isin(set(suspended().gid))].reset_index(drop=True)


def games():
    g = _ORIG[2]()
    return g[~g.gid.isin(set(suspended().gid))].reset_index(drop=True)


def install():
    """Monkeypatch the Phase II data module so Phase II pipelines run on the corrected tables."""
    D.plate_appearances, D.batting, D.games = plate_appearances, batting, games
