"""Phase II data layer: current NBA games/players (release files + ESPN scoreboard + ESPN summaries) and the
official injury reports (sportsdataverse archive + the NBA's own current PDF). Nothing in Phase I is overwritten."""
import json
import re
import zlib
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from apex import RAW, PROCESSED
from apex.data import fetch
from labs.basketball import build
from labs.basketball.nba_features import norm_name, SDV
from labs.basketball.refresh import URL, LEAGUE, LICENSE, apply_refresh

OUT = PROCESSED / "basketball" / "phase2"
ET = ZoneInfo("America/New_York")
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={}"
PDF_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}.pdf"
STATUSES = ["Out", "Doubtful", "Questionable", "Probable", "Available"]
STATS = ["pts", "reb", "ast", "fg3a", "fg3m"]


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")


def refresh_scoreboards(days=(-4, 8)):
    """New dated ESPN scoreboard snapshots around today (ET)."""
    today, st = datetime.now(ET), stamp()
    for sport, (league, extra) in LEAGUE.items():
        for k in range(days[0], days[1] + 1):
            d = (today + timedelta(days=k)).strftime("%Y%m%d")
            fetch(URL.format(league=league, d=d, extra=extra), f"scoreboard/{d}__{st}.json", sport,
                  "ESPN public scoreboard", LICENSE, pause=0.15)


def games(sport="nba"):
    issues = {}
    g = build.build_games(sport, range(2004, 2028) if sport == "nba" else range(2011, 2028), issues)
    return apply_refresh(g, sport, issues)


def parse_summary(path):
    """Player rows from an ESPN game summary; None unless the game is final."""
    d = json.loads(path.read_text())
    comp = d["header"]["competitions"][0]
    if not comp["status"]["type"].get("completed"):
        return None
    rows = []
    for bx in d["boxscore"].get("players", []):
        st = bx["statistics"][0]
        keys = st["keys"]
        for a in st["athletes"]:
            v = dict(zip(keys, a.get("stats") or []))

            def num(k):
                try:
                    return float(v[k])
                except (KeyError, ValueError):
                    return 0.0

            def pair(k):
                m, _, n = str(v.get(k, "0-0")).partition("-")
                return (float(m or 0), float(n or 0)) if m.isdigit() else (0.0, 0.0)

            fg = pair("fieldGoalsMade-fieldGoalsAttempted")
            tp = pair("threePointFieldGoalsMade-threePointFieldGoalsAttempted")
            ft = pair("freeThrowsMade-freeThrowsAttempted")
            rows.append({"game_id": int(comp["id"]), "athlete_id": int(a["athlete"]["id"]),
                         "athlete_display_name": a["athlete"]["displayName"], "team_id": int(bx["team"]["id"]),
                         "starter": bool(a.get("starter")), "minutes": num("minutes"), "points": num("points"),
                         "rebounds": num("rebounds"), "assists": num("assists"), "turnovers": num("turnovers"),
                         "field_goals_made": fg[0], "field_goals_attempted": fg[1], "free_throws_made": ft[0],
                         "free_throws_attempted": ft[1], "three_point_field_goals_made": tp[0],
                         "three_point_field_goals_attempted": tp[1], "offensive_rebounds": num("offensiveRebounds"),
                         "defensive_rebounds": num("defensiveRebounds"), "steals": num("steals"),
                         "blocks": num("blocks"), "fouls": num("fouls"),
                         "athlete_position_abbreviation": a["athlete"].get("position", {}).get("abbreviation")})
    return rows


def summary_rows(game_id):
    """Cached summary for a final game. Non-final responses are stored under a dated name and retried later."""
    base = RAW / "nba" / "summary"
    for f in sorted(base.glob(f"{game_id}__*.json")):
        r = parse_summary(f)
        if r is not None:
            return r
    path = fetch(SUMMARY.format(game_id), f"summary/{game_id}__{stamp()}.json", "nba", "ESPN public game summary",
                 LICENSE, pause=0.25)
    return parse_summary(path)


def players(g):
    """All NBA player-game rows (DNP rows have minutes 0); release files plus summaries for newer finals."""
    cols = ["game_id", "athlete_id", "athlete_display_name", "team_id", "starter", "minutes", "points", "rebounds",
            "assists", "turnovers", "field_goals_attempted", "free_throws_attempted",
            "three_point_field_goals_attempted", "three_point_field_goals_made", "field_goals_made",
            "free_throws_made", "offensive_rebounds", "defensive_rebounds", "steals", "blocks", "fouls",
            "athlete_position_abbreviation"]
    frames = []
    for y in range(2004, 2028):
        d = pd.read_parquet(RAW / "nba" / "espn_nba_player_boxscores" / f"player_box_{y}.parquet", columns=cols)
        frames.append(d[d.athlete_id.notna()])
    p = pd.concat(frames, ignore_index=True)
    for c in cols[5:]:
        if c != "athlete_position_abbreviation":
            p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0)
    p["game_id"] = p.game_id.astype("int64")
    have = set(p.game_id)
    recent = g[g.completed & (g.tip > pd.Timestamp("2026-12-01", tz="UTC")) & ~g.game_id.isin(have)]
    extra = [r for gid in recent.game_id for r in (summary_rows(int(gid)) or [])]
    if extra:
        p = pd.concat([p, pd.DataFrame(extra)], ignore_index=True)
    p["athlete_id"] = p.athlete_id.astype("int64")
    p["team_id"] = p.team_id.astype("int64")
    p["starter"] = p.starter.fillna(False).astype(bool)
    p = p.drop_duplicates(["game_id", "athlete_id"], keep="first")
    p = p[p.game_id.isin(set(g.game_id[g.completed]))]
    return p.rename(columns={"points": "pts", "rebounds": "reb", "assists": "ast",
                             "three_point_field_goals_attempted": "fg3a", "three_point_field_goals_made": "fg3m"}
                    ).reset_index(drop=True)


# ---------------------------------------------------------------- injury reports
def pdf_rows(path, when_et):
    """Rows of an official NBA injury report PDF: (game_date, team, player, status)."""
    raw = path.read_bytes()
    cols = [(0, "date"), (100, "time"), (180, "matchup"), (240, "team"), (400, "player"), (570, "status"),
            (650, "reason")]
    out, date, team = [], None, None
    for s in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            txt = zlib.decompress(s)
        except zlib.error:
            continue
        if b" Tj" not in txt:
            continue
        for block in re.findall(rb"BT\n(.*?)ET", txt, re.S):
            cells = re.findall(rb"(-?[\d.]+) (-?[\d.]+) Td \(((?:\\.|[^\\)])*)\) Tj", block)
            if not cells:
                continue
            x = float(cells[0][0])
            text = " ".join(c[2].decode("latin-1") for c in cells).replace("\\(", "(").replace("\\)", ")")
            col = [n for lo, n in cols if x >= lo][-1]
            if col == "date" and re.fullmatch(r"\d\d/\d\d/\d{4}", text):
                date = datetime.strptime(text, "%m/%d/%Y").strftime("%Y-%m-%d")
            elif col == "team" and text != "Team" and not re.match(r"Page \d|Injury Report", text):
                team = text
            elif col == "player" and "," in text and date and team:
                out.append({"game_date": date, "team": team, "report_player_name": text, "current_status": None})
            elif col == "status" and out and text in STATUSES:
                out[-1]["current_status"] = text
            elif col == "reason" and "NOT YET SUBMITTED" in text.replace("  ", " ") and date and team:
                out.append({"game_date": date, "team": team, "report_player_name": None, "current_status": None})
    d = pd.DataFrame(out)
    if len(d):
        d["report_datetime"] = when_et
    return d


def latest_official_pdf(max_steps=96):
    """Newest report the NBA has published, searching back in 15-minute steps. (None, None) if unreachable."""
    now = datetime.now(ET)
    t = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    for k in range(max_steps):
        w = t - timedelta(minutes=15 * k)
        name = w.strftime("%Y-%m-%d_%I_%M%p")
        try:
            path = fetch(PDF_URL.format(name), f"nba_official_injury_pdf/Injury-Report_{name}.pdf", "nba",
                         "NBA official injury report (public PDF)", "NBA.com terms apply; facts only; not redistributed",
                         pause=0.2)
        except Exception:
            continue
        rows = pdf_rows(path, w.replace(tzinfo=None))
        if len(rows):
            return rows, w.astimezone(timezone.utc)
    return None, None


RESEARCH_SNAPSHOT = "injury_report_2027__20261214T0500Z.parquet"  # archive state used to build the research frames


def snapshot_time(path):
    """retrieved_at (UTC ISO) from the dated file name; the undated release file has none."""
    m = re.search(r"__(\d{8}T\d{4}Z)", path.name)
    return datetime.strptime(m.group(1), "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc).isoformat() if m else None


def injury_snapshot(base, pinned=None):
    """pinned=None: newest dated 2027 snapshot (live use). pinned=<file name>: exactly that file (research)."""
    if pinned:
        return base / pinned
    newest = sorted(base.glob("injury_report_2027__*.parquet"))
    return newest[-1] if newest else base / "injury_report_2027.parquet"


def injuries(g, fresh_archive=False, live=False, snapshot=RESEARCH_SNAPSHOT):
    """Long table (report_utc, date_et, team_id, name, status). status is None for 'not yet submitted'.
    Research callers get the pinned snapshot (reproducible); live callers (fresh_archive or live) get the newest and
    info["snapshot"] records which file was used and when it was retrieved."""
    """Long table (report_utc, date_et, team_id, name, status). status is None for 'not yet submitted'."""
    cols = ["report_datetime", "game_date", "team", "report_player_name", "current_status"]
    base = RAW / "nba" / "nba_stats_injury_report"
    frames = [pd.read_parquet(base / f"injury_report_{y}.parquet", columns=cols) for y in range(2019, 2027)]
    if fresh_archive:
        fetch(f"{SDV}/nba_stats_injury_report/injury_report_2027.parquet",
              f"nba_stats_injury_report/injury_report_2027__{stamp()}.parquet", "nba",
              "sportsdataverse-data (official NBA injury reports)",
              "CC-BY-4.0 (sportsdataverse-data); upstream NBA official injury report", pause=0.05)
    snap = injury_snapshot(base, None if (fresh_archive or live) else snapshot)
    frames.append(pd.read_parquet(snap, columns=cols))
    info = {"snapshot": {"file": snap.name, "retrieved_at": snapshot_time(snap)}}
    if live:
        rows, when = latest_official_pdf()
        info["official_pdf_utc"] = when.isoformat() if when else None
        if rows is not None:
            frames.append(rows[cols])
    r = pd.concat(frames, ignore_index=True)
    r["report_utc"] = pd.to_datetime(r.report_datetime).dt.tz_localize(
        ET, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    r = r[r.report_utc.notna() & r.team.notna()]
    names = {}
    for side in ("home", "away"):
        for i, n in g[[f"{side}_id", f"{side}_display_name"]].dropna().drop_duplicates().itertuples(index=False):
            names[norm_name(n)] = int(i)
    names["los angeles clippers"] = names.get("la clippers", names.get("los angeles clippers"))
    tk = {t: names.get(norm_name(t)) for t in r.team.unique()}

    def pname(n):
        if not isinstance(n, str):
            return None
        last, _, first = n.partition(",")
        return norm_name(f"{first} {last}")

    pn = {n: pname(n) for n in r.report_player_name.dropna().unique()}
    out = pd.DataFrame({"report_utc": r.report_utc, "date_et": pd.to_datetime(r.game_date).dt.strftime("%Y-%m-%d"),
                        "team_id": r.team.map(tk), "name": r.report_player_name.map(pn),
                        "status": r.current_status.where(r.current_status.isin(STATUSES))})
    out = out[out.team_id.notna()].astype({"team_id": "int64"})
    info["latest_report_utc"] = out.report_utc.max().isoformat()
    return out.reset_index(drop=True), info


def status_at(inj, g, cutoff_hours, as_of=None):
    """{(game_id, team_id): (submitted, {name: status})} from the latest report published at least `cutoff_hours`
    before tip (and not after `as_of`)."""
    sides = pd.concat([g[["game_id", "date_et", "tip", f"{s}_id"]].rename(columns={f"{s}_id": "team_id"})
                       for s in ("home", "away")])
    sides = sides.dropna(subset=["team_id"]).astype({"team_id": "int64"})
    m = inj.merge(sides, on=["date_et", "team_id"])
    m = m[m.report_utc <= m.tip - pd.Timedelta(hours=cutoff_hours)]
    if as_of is not None:
        m = m[m.report_utc <= as_of]
    m = m[m.report_utc == m.groupby(["game_id", "team_id"]).report_utc.transform("max")]
    out = {}
    for key, d in m.groupby(["game_id", "team_id"], sort=False):
        listed = {n: s for n, s in zip(d.name, d.status) if isinstance(n, str) and isinstance(s, str)}
        submitted = bool(listed) or d.name.notna().any()
        out[(int(key[0]), int(key[1]))] = (submitted, listed)
    return out
