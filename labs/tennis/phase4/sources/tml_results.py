"""Tennis RESULTS from TennisMyLife season CSVs (stats.tennismylife.org) as the ESPN-free outcome source.

Status: OK for private non-commercial research (site terms: personal/educational/non-commercial research only; no redistribution of raw CSVs;
robots.txt allows /). Not for ad-supported or paid surfaces. Limits: tour-level (ATP/WTA, Challenger/ITF coverage partial) and only a per-tournament
`tourney_date` (week start), no match start time, and publication lags play by days: this is a RESULT source, not a FIXTURE source.
There is NO cleared free fixtures/schedule source (ATP/WTA sites prohibit scraping; ESPN paused). Fetch: new dated file via apex.data.fetch.
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from apex import RAW
from apex.data import fetch

TMLW = "https://stats.tennismylife.org/data"
LICENSE = "TennisMyLife: personal, educational, non-commercial research only; no redistribution of raw CSV"


def collect(tour: str, year: int, st: str = None) -> Path:
    suffix = "" if tour == "atp" else "_wta"
    st = st or datetime.now(timezone.utc).strftime("%Y%m%dT%H")
    return fetch(f"{TMLW}/{year}{suffix}.csv", f"p4/tml/{tour}_{year}_{st}.csv", "tennis", "stats.tennismylife.org", LICENSE, pause=1.0)


def norm(n: str) -> str:
    return " ".join(str(n).lower().replace(".", "").replace("-", " ").split()[-2:]) if isinstance(n, str) else ""


def results(path) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False)
    d = d[d.winner_name.notna() & d.loser_name.notna() & d.score.notna()]
    d = d[~d.score.astype(str).str.contains("W/O|Walk|RET|DEF", case=False, regex=True)]
    return pd.DataFrame({"tourney": d.tourney_name, "week_start": pd.to_datetime(d.tourney_date.astype(int).astype(str), format="%Y%m%d"),
                         "round": d["round"], "winner": d.winner_name.map(norm), "loser": d.loser_name.map(norm), "score": d.score,
                         "best_of": d.best_of})


def parity(new: pd.DataFrame, espn_done: pd.DataFrame) -> dict:
    """espn_done columns: winner, loser (normalised with norm), date. Join on unordered player pair within 21 days of the tournament week."""
    m = espn_done.merge(new, on=["winner", "loser"], how="left", indicator=True)
    m = m[((m.date - m.week_start).abs() <= pd.Timedelta(days=21)) | (m._merge == "left_only")]
    return {"espn_matches": int(len(espn_done)), "found_in_tml": int((m._merge == "both").sum())}
