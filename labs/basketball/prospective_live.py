"""PROPOSAL (not wired): drop-in alternative to labs/basketball/prospective.py that runs with ESPN paused.

Same plugin contract (forecasts() / outcomes(pending)); models unchanged (nba-v2.1 game + player, nba-v3.0-pplay-shadow).
Difference: frames come from labs.basketball.phase4.live (no ESPN host is contacted; cached completed history plus the schedule on
disk, lineups archive, official injury PDF), and every record carries the staleness statement. NCAAM is paused by ops/focus.json and is
not produced here. To wire after audit: copy over prospective.py or point apex.daily at this module.

Dry run (never imports apex.ledger.record*, never writes artifacts/ledger):
    uv run python -m apex.resources run --name nba-data -- uv run python -m labs.basketball.prospective_live --dry-run
"""
import json
import os
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

from labs.basketball.phase2 import forecast_games as FG, forecast_players_v21 as FP
from labs.basketball.phase4 import live as LV
from labs.basketball.prospective import MODEL, _shadow_player_records   # unchanged audited helpers (importing does not run anything)


def forecasts():
    now = datetime.now(timezone.utc)
    g, p, inj, info, rep, ts = LV.build(now)
    LV.log_coverage(rep)
    out = []
    out += FG.nba(g, p, inj, info, now, MODEL["nba"])
    pl = FP.nba(g, p, inj, info, now, MODEL["nba"])
    out += pl
    try:   # shadow failures must never block production forecasts (same rule as prospective.py)
        if pl:
            out += _shadow_player_records(g, p, inj, info, now, pl)
    except Exception as ex:
        print(f"SHADOW player skipped: {type(ex).__name__}: {ex}", file=sys.stderr)
        traceback.print_exc()
    return LV.annotate(out, g, rep)


def outcomes(pending):
    """Player outcomes need box scores: no zero-cost cleared source exists. Active only with an explicit paid-tier switch
    (BALLDONTLIE_API_KEY and BALLDONTLIE_STATS=1); otherwise returns [] so no player forecast is scored on guessed data."""
    from labs.basketball.phase4.sources import balldontlie as B
    if not (os.environ.get(B.ENV_KEY) and os.environ.get(B.ENV_STATS) == "1") or not pending:
        return []
    import pandas as pd
    from labs.basketball.nba_features import norm_name
    g = LV.games()
    idx = g.set_index("game_id")
    wanted = {}
    for rec in pending:
        try:
            gid, pid = rec["event_id"].split(":p")
            gid = int(gid.split("-")[1])
        except (ValueError, IndexError):
            continue
        if gid in idx.index:
            wanted.setdefault(gid, []).append((rec, int(pid)))
    c = B.Client()
    out = []
    days = sorted({idx.loc[i, "date_et"] for i in wanted})
    rows = B.player_rows(c.stats(dates=days))
    by = {}
    for r in rows:
        by[(r["game_date"], norm_name(r["name"]))] = r
    from labs.basketball.phase2 import data as D
    names = D.players(g).drop_duplicates("athlete_id").set_index("athlete_id").athlete_display_name.to_dict()
    for gid, recs in wanted.items():
        day = idx.loc[gid, "date_et"]
        for rec, pid in recs:
            r = by.get((day, norm_name(names.get(pid, ""))))
            if r is None:
                continue          # unmatched: leave pending rather than guess "did not play"
            o = {"played": r["minutes"] > 0}
            if o["played"]:
                o.update({"pts": r["pts"], "reb": r["reb"], "ast": r["ast"], "min": r["minutes"], "fg3a": r["fg3a"],
                          "fg3m": r["fg3m"], "pra": r["pts"] + r["reb"] + r["ast"]})
            out.append((rec["event_id"], o, "https://api.balldontlie.io/v1/stats"))
    return out


def game_outcomes(pending_ids):
    """Partial game scores for the ledger reconciler (not part of the plugin contract; offered for wiring after audit)."""
    from labs.basketball.phase4 import reconcile_live as RL
    now = datetime.now(timezone.utc)
    g = LV.games()
    miss = g[g.tip < now]
    days = sorted({t.strftime("%Y-%m-%d") for t in miss[miss.game_id.isin({int(i.split("-")[1]) for i in pending_ids})].tip})
    ts, _ = LV.tsdb_scores(days, now, fetch=True)
    return RL.scores_from_tsdb(pending_ids, g, ts)


# ----------------------------------------------------------------------------- dry run (child process, no ledger)
def _child(out):
    Path(out).write_text(json.dumps(forecasts(), default=str))


def dry_run():
    from apex import ROOT
    from apex.ledger import REQUIRED     # constant only; no ledger function is called
    ledger_files = [ROOT / "artifacts" / "ledger" / n for n in ("forecasts.jsonl", "outcomes.jsonl")]
    before = [(f.stat().st_size, f.stat().st_mtime_ns) if f.exists() else None for f in ledger_files]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "out.json"
        r = subprocess.run([sys.executable, "-m", "labs.basketball.prospective_live", "--child", str(out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=45 * 60)
        if r.returncode:
            raise RuntimeError(r.stderr[-2500:])
        recs = json.loads(out.read_text())
    after = [(f.stat().st_size, f.stat().st_mtime_ns) if f.exists() else None for f in ledger_files]
    bad = [x["event_id"] for x in recs if any(k not in x for k in REQUIRED)]
    by = {}
    for x in recs:
        by.setdefault((x["kind"], x["model_version"]), []).append(x)
    stale = [x["event_id"] for x in recs if STALE_MARK not in " ".join(x["limitations"])]
    res = {"records": len(recs), "by_model": {f"{k[0]}/{k[1]}": len(v) for k, v in by.items()}, "missing_required": bad,
           "without_staleness_statement": stale, "ledger_untouched": before == after,
           "event_start_range": [min((x["event_start"] for x in recs), default=None), max((x["event_start"] for x in recs), default=None)],
           "stderr_tail": r.stderr[-400:]}
    print(json.dumps(res, indent=1))
    return res


STALE_MARK = "features for games after that date are stale"

if __name__ == "__main__":
    if "--child" in sys.argv:
        _child(sys.argv[sys.argv.index("--child") + 1])
    elif "--dry-run" in sys.argv:
        dry_run()
    else:
        print(__doc__)
