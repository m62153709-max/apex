"""Prospective plugin (apex.daily): NBA and NCAAM game forecasts and NBA player forecasts, plus player outcomes."""
from datetime import datetime, timedelta, timezone

from labs.basketball.phase2 import data as D, forecast_games as FG, forecast_players_v21 as FP

MODEL = {"nba": "nba-v2.1", "ncaam": "ncaam-v2.0"}  # nba-v2.1: validation-selected BB-E09..E18 models


SHADOW_PLAYER = "nba-v3.0-pplay-shadow"   # BB-E19 participation, SHADOW only: recorded beside nba-v2.1, never replaces it
SHADOW_NCAAM = "ncaam-v3.0-kf"            # BB-E50/E57 conference-aware filter, SHADOW only: recorded beside ncaam-v2.0


def _shadow_player_records(g, p, inj, info, now, phase2_records):
    """One participation-only record per Phase II player record (same event_id), under its own model_version.
    Fallback rows carry the Phase II value, are flagged, and are excluded from the paired comparison."""
    from labs.basketball.phase3.minutes import shadow as S
    ph = {r["event_id"]: r["distribution"]["p_play"] for r in phase2_records}
    sh = S.shadow_player_p_play(g, p, inj, info, now, phase2=ph)
    by = {r["event_id"]: r for r in phase2_records}
    out = []
    for eid, v in sh.items():
        base = by.get(eid)
        if base is None:
            continue
        pv = v["p_play_v3"] if not v["fallback"] else v["p_play_phase2"]
        if pv is None:
            continue
        out.append({"event_id": eid, "sport": "nba", "kind": "player", "lab": "basketball", "event_start": base["event_start"],
                    "description": base["description"], "model_version": SHADOW_PLAYER, "experiment_id": "BB-E19",
                    "information_cutoff": now.isoformat(), "distribution": {"p_play": round(float(pv), 5)},
                    "assumptions": ["Participation probability only (no stat distributions)", "SHADOW mode: recorded beside nba-v2.1"],
                    "missing_information": base["missing_information"],
                    "limitations": list(v["limitations"]) + ["Primary paired comparison uses hours_to_tip <= 2 and fallback == False"],
                    "factors": {"p_play_phase2": v["p_play_phase2"], "fallback": bool(v["fallback"]),
                                "fallback_reason": v["fallback_reason"], "hours_to_tip": v.get("hours_to_tip"),
                                "audit_status_BB_E19": v.get("audit_status_BB_E19"), "model_source": v.get("model_source"),
                                "injury_snapshot": v["snapshot"], "claim": v.get("claim")},
                    "data_completeness": base["data_completeness"]})
    return out


def _paused():
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "ops" / "focus.json"
    return json.loads(f.read_text()).get("paused_labs", {}) if f.exists() else {}


def forecasts_espn():
    now = datetime.now(timezone.utc)
    D.refresh_scoreboards(days=(-10, 8))
    out = []
    g = D.games("nba")
    p = D.players(g)
    inj, info = D.injuries(g, fresh_archive=True, live=True)
    out += FG.nba(g, p, inj, info, now, MODEL["nba"])
    pl = FP.nba(g, p, inj, info, now, MODEL["nba"])
    out += pl
    ncaam_paused = "ncaam" in _paused()
    ng = None if ncaam_paused else D.games("ncaam")
    if not ncaam_paused:
        out += FG.ncaam(ng, now, MODEL["ncaam"])
    # Shadow candidates (audited for shadow recording only). A failure here must never block production forecasts.
    for name, fn in (("player", lambda: _shadow_player_records(g, p, inj, info, now, pl) if pl else []),
                     ("ncaam", lambda: [] if ncaam_paused else __import__("labs.basketball.phase3.ncaam.shadow", fromlist=["records"]).records(ng, now))):
        try:
            out += fn()
        except Exception as ex:   # logged to stderr/daily.log, not fatal
            import sys, traceback
            print(f"SHADOW {name} skipped: {type(ex).__name__}: {ex}", file=sys.stderr); traceback.print_exc()
    return out


def outcomes_espn(pending):
    """pending: player ledger records whose games have elapsed. Uses ESPN game summaries (final games only)."""
    out, cache = [], {}
    for rec in pending:
        eid = rec["event_id"]
        try:
            game, pid = eid.split(":p")
            gid, pid = int(game.split("-")[1]), int(pid)
        except (ValueError, IndexError):
            continue
        if gid not in cache:
            cache[gid] = D.summary_rows(gid)
        rows = cache[gid]
        if not rows:
            continue
        r = next((x for x in rows if x["athlete_id"] == pid), None)
        played = r is not None and r["minutes"] > 0
        o = {"played": played}
        if played:
            o.update({"pts": r["points"], "reb": r["rebounds"], "ast": r["assists"], "min": r["minutes"],
                      "fg3a": r["three_point_field_goals_attempted"], "fg3m": r["three_point_field_goals_made"],
                      "pra": r["points"] + r["rebounds"] + r["assists"]})
        out.append((eid, o, D.SUMMARY.format(gid)))
    return out


# --- Active entry points (apex.daily): ESPN is paused (ops/source_policy.json), so the audited zero-cost live layer is used.
# Audit: research/audits/AUDIT_PHASE4_NBA_LIVE.md. Rollback: point these two at forecasts_espn / outcomes_espn.
def forecasts():
    from labs.basketball import prospective_live
    return prospective_live.forecasts()


def outcomes(pending):
    from labs.basketball import prospective_live
    return prospective_live.outcomes(pending)
