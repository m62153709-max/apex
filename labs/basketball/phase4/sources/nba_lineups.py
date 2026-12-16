"""Parser for NBA daily expected/confirmed lineups (static JSON already archived by labs.intelligence.prospective).

Status: AMBIGUOUS-leaning-OK, private research only, same NBA.com terms s.9 as the injury PDFs (no gambling use, no
raw/player-level publication, attribute NBA.com). This module does NO network access; it only reads files already
cached under data/raw/nba/pregame/. Not cleared for any new host; the fetch itself stays in prospective.py (not edited).
Fields: lineupStatus (Expected/Confirmed), position, rosterStatus, per-player `timestamp` (ET, naive).
"""
import json
from pathlib import Path

import pandas as pd

COLS = ["game_id", "game_status", "home_abbr", "away_abbr", "side", "team", "player_id", "player", "lineup_status",
        "position", "roster_status", "stamp_et"]


def parse(path) -> pd.DataFrame:
    rows = []
    for g in json.loads(Path(path).read_text()).get("games", []):
        for side in ("homeTeam", "awayTeam"):
            t = g[side]
            for p in t.get("players", []):
                rows.append({"game_id": g["gameId"], "game_status": g.get("gameStatusText"),
                             "home_abbr": g["homeTeam"]["teamAbbreviation"], "away_abbr": g["awayTeam"]["teamAbbreviation"],
                             "side": side[:4], "team": t["teamAbbreviation"], "player_id": p["personId"],
                             "player": p.get("playerName"), "lineup_status": p.get("lineupStatus"),
                             "position": p.get("position"), "roster_status": p.get("rosterStatus"),
                             "stamp_et": pd.to_datetime(p.get("timestamp"))})
    return pd.DataFrame(rows, columns=COLS)
