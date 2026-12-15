"""Current data -> feature frame at a given injury-information cutoff (shared by research and prospective)."""
import pandas as pd

from labs.basketball.phase2 import data as D, features as F, models as M


def status_for(inj, g, cutoff_hours, live_as_of=None):
    """Completed games: latest report >= cutoff_hours before tip. Scheduled games (if live_as_of): latest report."""
    s = D.status_at(inj, g[g.completed], cutoff_hours)
    if live_as_of is not None:
        s.update(D.status_at(inj, g[~g.completed], 0, as_of=live_as_of))
    return s


def frame(g, p, status, keep=None, first_season=2012):
    return M.prepare(F.build(g, p, status, first_season=first_season, keep=keep), g)
