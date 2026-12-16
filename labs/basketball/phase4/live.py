"""Zero-cost, ESPN-free NBA live data layer: returns the frames the basketball plugin expects (games, players, injuries,
info) plus an explicit staleness / freshness record. Models are NOT touched.

Sources (nothing here contacts an ESPN host):
  schedule + tip times : release schedule already on disk (cached ESPN-derived, full season, ESPN ids), cross-checked against
                         the NBA daily_lineups JSON snapshots already archived by labs.intelligence.prospective (no network here)
  results              : cached completed history only (last ESPN-cached game). TheSportsDB scores (partial, <=3 events/day) are
                         fetched sparingly for the stale days and RECORDED, but are NOT injected into the model frame (partial,
                         selection-biased coverage and no box-score fields, so the audited features would be silently altered)
  players              : cached player box history (cache-only; the ESPN summary fetch is disabled)
  injuries             : sportsdataverse archive + the NBA official injury PDF (phase2 code, unchanged)
What is stale: results-based features (Elo/form/efficiency, player rolling stats) for any game after `results_through`.
What is not: schedule-based features (rest, back-to-back; the schedule lists unfinished games) and the injury status.
"""
import json
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from apex import PROCESSED, RAW
from labs.basketball.phase2 import data as D

ET = ZoneInfo("America/New_York")
PREGAME = RAW / "nba" / "pregame"
TSDB_DIRS = [RAW / "nba" / "p4" / "tsdb_live", RAW / "nba" / "p4" / "tsdb"]   # live fetches go to tsdb_live (replay parity tests read tsdb)
COVERAGE_LOG = PROCESSED / "basketball_p4" / "live_coverage.jsonl"
HARD_STALE_DAYS = 10          # beyond this the layer refuses to forecast (LiveLayerTooStale)
TSDB_MAX_REQUESTS = 3         # per run; the free key allows 3 events/day and rate-limits (429 after ~15 requests)
TSDB_REUSE_HOURS = 3
ESPN_TO_NBA = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
STALE_PHRASE = "completed results in the model frame run through {d}; features for games after that date are stale"


class LiveLayerTooStale(RuntimeError):
    pass


def nba_abbr(espn_abbr: str) -> str:
    return ESPN_TO_NBA.get(espn_abbr, espn_abbr)


# ------------------------------------------------------------------ frames (no ESPN)
@contextmanager
def _cache_only_summaries():
    """phase2.players() fetches ESPN summaries for recent finals that are not cached; with ESPN paused that raises
    SourcePaused. Replace it by a cache-only reader for the duration of the call."""
    orig = D.summary_rows

    def cached(game_id):
        for f in sorted((RAW / "nba" / "summary").glob(f"{game_id}__*.json")):
            r = D.parse_summary(f)
            if r is not None:
                return r
        return None
    D.summary_rows = cached
    try:
        yield
    finally:
        D.summary_rows = orig


def games():
    """Release schedule + cached results (phase2 code; reads files only)."""
    return D.games("nba")


def players(g):
    with _cache_only_summaries():
        return D.players(g)


def injuries(g, now=None):
    """Official injury information; network only to github (sportsdataverse) and the NBA injury PDF host."""
    return D.injuries(g, fresh_archive=True, live=True)


# ------------------------------------------------------------------ NBA daily_lineups (cached, no network)
_FILE = re.compile(r"lineups_(\d{8})_(\d{8}T\d{6}Z)\.json$")


def _tip_utc(day: str, text: str):
    m = re.match(r"\s*(\d{1,2}):(\d\d)\s*([ap])m\s*ET", text or "", re.I)
    if not m:
        return None
    h, mi, ap = int(m.group(1)) % 12, int(m.group(2)), m.group(3).lower()
    t = datetime.strptime(day, "%Y%m%d").replace(hour=h + (12 if ap == "p" else 0), minute=mi, tzinfo=ET)
    return pd.Timestamp(t.astimezone(timezone.utc))


def lineup_files(root=PREGAME):
    """{day: [(snapshot_utc, path)]} for every cached daily_lineups snapshot."""
    out = {}
    for p in sorted(root.glob("*/lineups_*.json")):
        m = _FILE.search(p.name)
        if m:
            out.setdefault(m.group(1), []).append((datetime.strptime(m.group(2), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc), p))
    return {d: sorted(v) for d, v in out.items()}


def lineup_games(root=PREGAME) -> pd.DataFrame:
    """Latest snapshot per lineup day. One row per game. tip_utc is only derived while gameStatus == 1 (scheduled), when the
    status text is the tip time ('7:00 pm ET'); later the text becomes a clock/Final."""
    rows = []
    for day, snaps in lineup_files(root).items():
        at, p = snaps[-1]
        for g in json.loads(p.read_text()).get("games", []):
            pl = g["homeTeam"].get("players", []) + g["awayTeam"].get("players", [])
            rows.append({"day": day, "nba_game_id": g["gameId"], "game_status": g.get("gameStatus"),
                         "status_text": g.get("gameStatusText"), "home": g["homeTeam"]["teamAbbreviation"],
                         "away": g["awayTeam"]["teamAbbreviation"], "snapshot_utc": pd.Timestamp(at),
                         "tip_utc": _tip_utc(day, g.get("gameStatusText")) if g.get("gameStatus") == 1 else None,
                         "n_confirmed": sum(q.get("lineupStatus") == "Confirmed" for q in pl), "n_players": len(pl)})
    return pd.DataFrame(rows, columns=["day", "nba_game_id", "game_status", "status_text", "home", "away", "snapshot_utc",
                                       "tip_utc", "n_confirmed", "n_players"])


def schedule_check(g: pd.DataFrame, lu: pd.DataFrame) -> dict:
    """Cross-check the release schedule against lineups days present in the archive. Matches on (ET date, home, away)."""
    s = g.assign(h=g.home_abbreviation.map(nba_abbr), a=g.away_abbreviation.map(nba_abbr))
    key = {(r.date_et, r.h, r.a): r for r in s.itertuples()}
    matched, tip_diff, lineup_only, ids = 0, [], [], {}
    for r in lu.itertuples():
        d = f"{r.day[:4]}-{r.day[4:6]}-{r.day[6:]}"
        x = key.get((d, r.home, r.away))
        if x is None:
            lineup_only.append(f"{r.day} {r.away}@{r.home}")
            continue
        matched += 1
        ids[r.nba_game_id] = int(x.game_id)
        if r.tip_utc is not None and pd.notna(r.tip_utc):
            diff = (r.tip_utc - x.tip).total_seconds() / 60
            if abs(diff) > 0.5:
                tip_diff.append({"game_id": int(x.game_id), "schedule_tip": x.tip.isoformat(), "lineups_tip": r.tip_utc.isoformat(), "minutes": diff})
    days = set(lu.day)
    sched_only = [f"{d} {x.a}@{x.h}" for (d, x_h, x_a), x in key.items()
                  if d.replace("-", "") in days and not ((lu.day == d.replace("-", "")) & (lu.home == x_h) & (lu.away == x_a)).any()]
    return {"lineup_days": sorted(days), "lineup_games": int(len(lu)), "matched_to_schedule": matched,
            "lineup_only": lineup_only, "schedule_only_on_lineup_days": sched_only, "tip_mismatch": tip_diff,
            "nba_to_espn_game_id": ids}


# ------------------------------------------------------------------ TheSportsDB (sparing) and staleness
def _recent_tsdb_file(day_utc: str, now: datetime):
    best = None
    for f in (x for d in TSDB_DIRS for x in d.glob(f"nba_{day_utc}__*.json")):
        m = re.search(r"__(\d{8}T\d{4}Z)", f.name)
        t = datetime.strptime(m.group(1), "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
        if best is None or t > best[0]:
            best = (t, f)
    return best


def tsdb_scores(days_utc, now: datetime, fetch: bool = True, max_requests: int = TSDB_MAX_REQUESTS):
    """Final scores for the given UTC dates. Reuses a cached snapshot younger than TSDB_REUSE_HOURS (or any snapshot if the day
    is more than a day old and already had finals); otherwise at most `max_requests` new requests. Returns (frame, log)."""
    from labs.basketball.phase4.sources import thesportsdb as T
    frames, log, used = [], [], 0
    for d in days_utc:
        got = _recent_tsdb_file(d, now)
        old_enough = got and (now - got[0]) < timedelta(hours=TSDB_REUSE_HOURS)
        path = got[1] if old_enough else None
        if path is None and fetch and used < max_requests:
            used += 1
            try:
                from apex.data import fetch
                path = fetch(f"{T.BASE}/eventsday.php?d={d}&l={T.LEAGUES['nba']}", f"p4/tsdb_live/nba_{d}__{now.strftime('%Y%m%dT%H00Z')}.json",
                             "nba", "TheSportsDB eventsday", T.LICENSE, pause=3.0)
                log.append({"day": d, "action": "fetched"})
            except Exception as e:     # 429 / network: record, fall back to any older snapshot
                log.append({"day": d, "action": "failed", "error": type(e).__name__})
                path = got[1] if got else None
        elif path is None and got:
            path = got[1]
            log.append({"day": d, "action": "stale_cache"})
        elif path is None:
            log.append({"day": d, "action": "skipped_request_cap" if fetch else "no_fetch"})
        else:
            log.append({"day": d, "action": "cache"})
        if path is not None:
            frames.append(T.parse_day(path))
    cols = ["source", "event_id", "start_utc", "home", "away", "home_name", "away_name", "completed", "home_score", "away_score", "status"]
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)), log


def staleness(g: pd.DataFrame, now: datetime, tsdb: pd.DataFrame | None = None) -> dict:
    """What the model frame does not know. Missing = scheduled tip before now, no result in the frame."""
    done = g[g.completed]
    through = done.tip.max()
    missing = g[~g.completed & (g.tip < pd.Timestamp(now)) & g.home_id.notna()
                & (g.status_type_name == "STATUS_SCHEDULED") & (g.tip >= through)]
    per_team = pd.concat([missing.home_abbreviation, missing.away_abbreviation]).value_counts().to_dict()
    cov = 0
    if tsdb is not None and len(tsdb) and len(missing):
        tk = {(r.home, r.away, r.start_utc.strftime("%Y-%m-%d")) for r in tsdb.itertuples() if r.completed}
        from labs.basketball.phase4.sources.thesportsdb import nick
        cov = sum((nick(r.home_display_name), nick(r.away_display_name), r.tip.strftime("%Y-%m-%d")) in tk
                  for r in missing.itertuples())
    return {"results_through_utc": through.isoformat(), "days_stale": round((pd.Timestamp(now) - through).total_seconds() / 86400, 2),
            "missing_result_games": int(len(missing)), "missing_game_ids": [int(x) for x in missing.game_id],
            "stale_team_game_counts": {k: int(v) for k, v in per_team.items()},
            "tsdb_final_scores_available": int(cov),
            "tsdb_coverage": round(cov / len(missing), 3) if len(missing) else None}


def staleness_text(st: dict) -> str:
    d = st["results_through_utc"][:10]
    return (STALE_PHRASE.format(d=d) + f" ({st['missing_result_games']} games since then have no result in the frame, "
            f"{st['tsdb_final_scores_available']} of them with a partial TheSportsDB final score that is NOT used as a model input; "
            "schedule-based features (rest, back-to-back) are current, results-based features (strength, form, player rolling stats) are not)")


def freshness_report(g, now: datetime, info: dict | None = None, st: dict | None = None, lu: pd.DataFrame | None = None,
                     tsdb_log=None) -> dict:
    """Data-completeness / freshness record used by the plugin and written to the coverage log."""
    lu = lineup_games() if lu is None else lu
    st = st or staleness(g, now)
    chk = schedule_check(g, lu) if len(lu) else {}
    up = g[~g.completed & (g.tip > pd.Timestamp(now))]
    last_snap = lu.snapshot_utc.max() if len(lu) else None
    future_days = sorted(d for d in (set(lu.day) if len(lu) else set()) if d > now.astimezone(ET).strftime("%Y%m%d"))
    info = info or {}
    return {"as_of_utc": now.isoformat(), "staleness": st,
            "schedule": {"source": "release schedule on disk (full season, ESPN ids)", "upcoming_games": int(len(up)),
                         "last_scheduled_tip": up.tip.max().isoformat() if len(up) else None,
                         "lineups_days_cached": chk.get("lineup_days", []), "lineups_future_days_available": future_days,
                         "lineups_matched": chk.get("matched_to_schedule"), "lineups_only": chk.get("lineup_only", []),
                         "tip_mismatch": chk.get("tip_mismatch", []), "schedule_only_on_lineup_days": chk.get("schedule_only_on_lineup_days", [])},
            "lineups": {"latest_snapshot_utc": last_snap.isoformat() if last_snap is not None else None,
                        "age_hours": round((pd.Timestamp(now) - last_snap).total_seconds() / 3600, 1) if last_snap is not None else None},
            "injuries": {"archive_snapshot": info.get("snapshot"), "official_pdf_utc": info.get("official_pdf_utc"),
                         "latest_report_utc": info.get("latest_report_utc")},
            "tsdb": {"requests": tsdb_log or []}}


def completeness_text(rep: dict) -> str:
    s = rep["staleness"]
    inj = rep["injuries"]
    return (f"{staleness_text(s)}. Schedule from the release file ({rep['schedule']['upcoming_games']} upcoming games to "
            f"{(rep['schedule']['last_scheduled_tip'] or '')[:10]}); lineups snapshot {rep['lineups']['latest_snapshot_utc']}; "
            f"injury PDF {inj['official_pdf_utc']}.")


def log_coverage(rep: dict, path=COVERAGE_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rep, default=str) + "\n")


def annotate(records: list, g: pd.DataFrame, rep: dict) -> list:
    """Append the staleness record to every forecast (limitations, data_completeness, factors). Records are modified copies."""
    st = rep["staleness"]
    text = staleness_text(st)
    by_gid = {}
    for r in g.itertuples():
        by_gid[int(r.game_id)] = (r.home_abbreviation, r.away_abbreviation)
    out = []
    for r in records:
        r = dict(r)
        gid = int(str(r["event_id"]).split("-")[1].split(":")[0])
        h, a = by_gid.get(gid, (None, None))
        mh, ma = st["stale_team_game_counts"].get(h, 0), st["stale_team_game_counts"].get(a, 0)
        r["limitations"] = list(r.get("limitations", [])) + [text,
            "ESPN paused: schedule from the release file, tip times cross-checked to NBA daily_lineups when available"]
        r["data_completeness"] = f"{r.get('data_completeness', '')} | {completeness_text(rep)}"
        r["factors"] = {**r.get("factors", {}), "data_staleness": {
            "results_through_utc": st["results_through_utc"], "days_stale": st["days_stale"],
            "home_results_missing": mh, "away_results_missing": ma, "any_team_results_missing": bool(mh or ma)}}
        out.append(r)
    return out


def build(now: datetime | None = None, fetch_tsdb: bool = True):
    """(g, p, inj, info, report). Raises LiveLayerTooStale if the cached results are older than HARD_STALE_DAYS."""
    now = now or datetime.now(timezone.utc)
    g = games()
    st0 = staleness(g, now)
    if st0["days_stale"] > HARD_STALE_DAYS:
        raise LiveLayerTooStale(STALE_PHRASE.format(d=st0["results_through_utc"][:10]) +
                                f"; {st0['days_stale']} days exceeds {HARD_STALE_DAYS}. An authorised results source is needed.")
    p = players(g)
    inj, info = injuries(g, now)
    miss = g[g.game_id.isin(st0["missing_game_ids"])]
    days = sorted({t.strftime("%Y-%m-%d") for t in miss.tip}) if len(miss) else []
    ts, log = tsdb_scores(days, now, fetch=fetch_tsdb) if days else (pd.DataFrame(), [])
    st = staleness(g, now, ts)
    rep = freshness_report(g, now, info, st, tsdb_log=log)
    return g, p, inj, info, rep, ts

