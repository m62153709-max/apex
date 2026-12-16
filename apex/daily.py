"""Automated prospective cycle: `python -m apex.daily`.

Plugin contract: `labs/<lab>/prospective.py` defines
    forecasts() -> list[dict]      ledger-ready records (apex.ledger.REQUIRED, plus kind "game"|"player") for events
                                   that have not started. Refresh inputs with apex.data.fetch under NEW dated names.
    outcomes(pending) -> list[(event_id, outcome_dict, source)]   for elapsed kind="player" records of that lab.
Plugins never write the ledger. This runner records, tags the horizon, reconciles, anchors and scores.
"""
import fcntl, importlib, json, subprocess, sys, tempfile, traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from . import ROOT, EXPORT, ledger, reconcile, prospective

TIMEOUT = 45 * 60

def horizon(start: str, now: datetime) -> str:
    h = (datetime.fromisoformat(start.replace("Z", "+00:00")) - now).total_seconds() / 3600
    return "T-6h" if h <= 6 else "T-24h" if h <= 24 else "T-7d" if h <= 168 else "early"

def focus() -> dict:
    f = ROOT / "ops" / "focus.json"
    return json.loads(f.read_text()) if f.exists() else {}


def paused_labs() -> dict:
    return focus().get("paused_labs", {})


def plugins():
    """Active lab plugins: those not paused by the strategic focus (ops/focus.json); paused labs keep code and records."""
    paused = paused_labs()
    return sorted(p.parent.name for p in (ROOT / "labs").glob("*/prospective.py") if p.parent.name not in paused)

def _child(lab, what, out, pending):
    mod = importlib.import_module(f"labs.{lab}.prospective")
    if what == "forecasts":
        res = mod.forecasts()
    else:
        res = mod.outcomes(json.loads(Path(pending).read_text())) if hasattr(mod, "outcomes") else []
    Path(out).write_text(json.dumps(res, default=str))

def run_plugin(lab, what, pending=()):
    with tempfile.TemporaryDirectory() as d:
        out, pend = Path(d) / "out.json", Path(d) / "pending.json"
        pend.write_text(json.dumps(list(pending)))
        r = subprocess.run([sys.executable, "-m", "apex.daily", "--child", lab, what, str(out), str(pend)],
                           cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
        if r.returncode:
            raise RuntimeError(r.stderr[-1500:])
        return json.loads(out.read_text())

def main():
    lock = open(ROOT / "artifacts" / ".daily.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another cycle is running")
        return
    started = datetime.now(timezone.utc)
    ledger.verify()
    status = {}
    for lab in plugins():
        st = status[lab] = {"new": 0, "refused": 0, "offered": 0, "outcomes": 0, "errors": []}
        try:
            items = run_plugin(lab, "forecasts")
            now = datetime.now(timezone.utc)
            items = [{"kind": "game", **f, "horizon": horizon(f["event_start"], now)} for f in items]
            _, st["new"], st["refused"] = ledger.record_many(items)
            st["offered"] = len(items)
        except Exception as ex:
            if "SourcePaused" in str(ex) or "LiveLayerTooStale" in str(ex):   # a paused source is a policy state, not a failure
                st["paused"] = str(ex).strip().splitlines()[-1][:300]
            else:
                st["errors"].append(traceback.format_exc()[-1500:])
    try:
        reconcile.main()
    except Exception as ex:
        status["reconcile"] = ({"errors": [], "paused": str(ex)[:300]} if "SourcePaused" in str(ex)
                               else {"errors": [traceback.format_exc()[-1500:]]})
    done = {o["event_id"] for o in ledger.outcomes()}
    cutoff = datetime.now(timezone.utc) - timedelta(hours=4)
    due = [f for f in ledger.forecasts() if f["event_id"] not in done  # anything apex.reconcile does not cover
           and (f.get("kind") == "player" or f["sport"] not in ("nfl", "nba", "ncaam"))
           and datetime.fromisoformat(f["event_start"]) < cutoff]
    for lab in plugins():
        mine = [f for f in due if f.get("lab") == lab]
        if mine:
            try:
                status[lab]["outcomes"] = ledger.record_outcomes([tuple(x) for x in run_plugin(lab, "outcomes", mine)])
            except Exception as ex:
                if "SourcePaused" in str(ex):
                    status[lab]["paused"] = str(ex).strip().splitlines()[-1][:300]
                else:
                    status[lab]["errors"].append(traceback.format_exc()[-1500:])
    ledger.anchor()
    prospective.main()
    EXPORT.mkdir(parents=True, exist_ok=True)
    (EXPORT / "ops.json").write_text(json.dumps(
        {"started": started.isoformat(), "finished": datetime.now(timezone.utc).isoformat(),
         "ledger_records": ledger.verify(), "labs": status}, indent=1))
    print(json.dumps({k: {**v, "errors": len(v["errors"])} for k, v in status.items()}))

if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        _child(*sys.argv[2:6])
    else:
        main()
