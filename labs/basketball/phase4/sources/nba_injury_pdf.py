"""Official NBA injury report PDFs (ak-static.cms.nba.com) as the NBA injury source independent of ESPN.

Status: AMBIGUOUS-leaning-OK for private research (nba.com/termsofuse s.9: statistics for "private, non-commercial purposes", attribution to NBA.com,
never "in connection with any gambling activity", no "database ... of regularly updated statistics" without consent). No bot clause found.
Not publishable as raw/player-level data. Timestamp: the report time is in the file name (ET, 15-minute grid); that is the publish time.
New fetches go through apex.data.fetch under the existing dated names (already immutable); no new network code is needed beyond
phase2.latest_official_pdf, which is re-exported here. Parser is the phase2 parser (unchanged).
"""
from datetime import datetime
from pathlib import Path

import pandas as pd

from apex import RAW
from labs.basketball.phase2.data import pdf_rows, latest_official_pdf, ET  # noqa: F401  (re-export)

PDF_DIR = RAW / "nba" / "nba_official_injury_pdf"
SNAP_DIR = RAW / "nba" / "nba_stats_injury_report"


def report_time_et(path: Path) -> datetime:
    return datetime.strptime(path.stem.replace("Injury-Report_", ""), "%Y-%m-%d_%I_%M%p")


def cached_reports() -> pd.DataFrame:
    frames = []
    for p in sorted(PDF_DIR.glob("Injury-Report_*.pdf")):
        r = pdf_rows(p, report_time_et(p))
        if len(r):
            frames.append(r.assign(file=p.name))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parity(pdf: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Compare (report_datetime, game_date, team, player) -> status between PDF-parsed rows and the archived
    sportsdataverse copy of the same official reports, on the report times present in both."""
    ref = ref.copy()
    ref["report_datetime"] = pd.to_datetime(ref.report_datetime)
    pdf = pdf.copy()
    pdf["report_datetime"] = pd.to_datetime(pdf.report_datetime)
    pdf["game_date"] = pd.to_datetime(pdf.game_date).dt.strftime("%Y-%m-%d")
    ref["game_date"] = pd.to_datetime(ref.game_date).dt.strftime("%Y-%m-%d")
    k = ["report_datetime", "game_date", "team", "report_player_name"]
    shared_times = set(pdf.report_datetime) & set(ref.report_datetime)
    a = pdf[pdf.report_datetime.isin(shared_times) & pdf.report_player_name.notna()].drop_duplicates(k).set_index(k)
    b = ref[ref.report_datetime.isin(shared_times) & ref.report_player_name.notna()].drop_duplicates(k).set_index(k)
    both = a.index.intersection(b.index)
    mism = (a.loc[both].current_status.fillna("") != b.loc[both].current_status.fillna("")).sum()
    return {"pdf_times": int(pdf.report_datetime.nunique()), "shared_report_times": len(shared_times),
            "pdf_rows": int(len(a)), "ref_rows": int(len(b)), "joined": int(len(both)),
            "only_pdf": int(len(a.index.difference(b.index))), "only_ref": int(len(b.index.difference(a.index))),
            "status_mismatch": int(mism)}
