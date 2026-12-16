"""NBA outcome reconciliation at zero cost (ESPN paused). Returns ledger-ready tuples; this module NEVER writes the ledger.

Scoreable:
  * team final scores (game forecasts)  : TheSportsDB, only the games its free key lists (about 40%, <= 3 events/day). Coverage is
    recorded; coverage is NOT random (which 3 events it returns is source-chosen), so scores on this subset are reported as
    'partial' and never as league-wide performance.
  * with a free balldontlie key (not created): all final scores (games endpoint) -> use `scores_from_balldontlie`.
Not scoreable at zero cost:
  * player minutes/points/rebounds/assists/3PA/3PM (needs box scores; balldontlie ALL-STAR or equivalent)
  * p_play: no free source says who actually played. See `participation_labels` for the one-sided evidence that exists and why it is
    a diagnostic only.
"""
import re

import pandas as pd

from labs.basketball.phase4 import live as LV
from labs.basketball.phase4.sources import thesportsdb as T

TSDB_SOURCE = "https://www.thesportsdb.com/api/v1/json/123/eventsday.php (league 4387)"


def scores_from_tsdb(pending_ids, g: pd.DataFrame, ts: pd.DataFrame) -> list:
    """pending_ids: ledger event ids 'nba-<espn id>' of elapsed game forecasts. Matches on (home nick, away nick, UTC date)."""
    if ts is None or not len(ts):
        return []
    fin = {(r.home, r.away, r.start_utc.strftime("%Y-%m-%d")): r for r in ts.itertuples() if r.completed}
    idx = g.set_index("game_id")
    out = []
    for eid in pending_ids:
        m = re.fullmatch(r"nba-(\d+)", eid)
        if not m or int(m.group(1)) not in idx.index:
            continue
        r = idx.loc[int(m.group(1))]
        x = fin.get((T.nick(r.home_display_name), T.nick(r.away_display_name), r.tip.strftime("%Y-%m-%d")))
        if x is not None:
            out.append((eid, {"home_score": int(x.home_score), "away_score": int(x.away_score), "partial_source": "thesportsdb"}, TSDB_SOURCE))
    return out


def scores_from_balldontlie(pending_ids, g: pd.DataFrame, bdl_games: list) -> list:
    """Same contract with the balldontlie games list (free tier, needs a key; see sources/balldontlie.py)."""
    from labs.basketball.phase4.sources import balldontlie as B
    fin = {(d, h, a): (hs, as_) for d, h, a, hs, as_ in B.final_scores(bdl_games)}
    idx = g.set_index("game_id")
    out = []
    for eid in pending_ids:
        m = re.fullmatch(r"nba-(\d+)", eid)
        if not m or int(m.group(1)) not in idx.index:
            continue
        r = idx.loc[int(m.group(1))]
        key = (r.date_et, LV.nba_abbr(r.home_abbreviation), LV.nba_abbr(r.away_abbreviation))
        if key in fin:
            out.append((eid, {"home_score": fin[key][0], "away_score": fin[key][1]}, "https://api.balldontlie.io/v1/games"))
    return out


def participation_labels(root=LV.PREGAME) -> pd.DataFrame:
    """One-sided participation evidence from the archived NBA daily_lineups JSON (needs a snapshot taken at/after tip):
       rosterStatus == 'Inactive'  -> did_not_play = certain (not dressed)
       lineupStatus == 'Confirmed' & position set (starter) -> played = very probable (not certain: late scratch)
    'Active' non-starters are UNKNOWN (dressed players often get a DNP-coach's-decision). Because only the extremes are labelled, any
    log loss on this set is optimistic by construction: diagnostic only, never a ledger outcome."""
    from labs.basketball.phase4.sources import nba_lineups as NL
    rows = []
    for day, snaps in LV.lineup_files(root).items():
        for at, p in snaps:
            d = NL.parse(p)
            if not len(d) or not (d.game_status.isin(["Final"]) | d.game_status.str.contains(r"Q\d|Half|Final", na=False)).any():
                continue
            d = d.assign(day=day, snapshot_utc=at)
            rows.append(d)
    if not rows:
        return pd.DataFrame(columns=["day", "game_id", "player_id", "player", "label"])
    d = pd.concat(rows).sort_values("snapshot_utc").drop_duplicates(["game_id", "player_id"], keep="last")
    d["label"] = "unknown"
    d.loc[d.roster_status == "Inactive", "label"] = "did_not_play"
    d.loc[(d.lineup_status == "Confirmed") & d.position.fillna("").ne("") & (d.roster_status == "Active"), "label"] = "starter_probably_played"
    return d[["day", "game_id", "player_id", "player", "team", "label", "snapshot_utc"]]
