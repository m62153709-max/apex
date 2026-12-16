"""Scheduler and data health: `uv run python ops/health.py` -> artifacts/export/health.json (also refreshed by `python -m apex.prospective`).

Read-only on everything except health.json: reads artifacts/daily.log, `launchctl print` (via ops/schedule.py), artifacts/export/ops.json,
data/manifests/*.jsonl and the ledger's own read functions. Never runs a cycle and never touches the ledger.
"""
import importlib.util, json, os, re, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "artifacts" / "export"
LOG = ROOT / "artifacts" / "daily.log"
STALE_HOURS = 9  # longest gap between scheduled slots is 9 h (22:00 -> 07:00)

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _iso(t): return t.astimezone(timezone.utc).isoformat()

def _parse(s):
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except Exception:
        return None

def next_slot(now, times):
    """Next scheduled local time after `now` (aware datetime)."""
    local = now.astimezone()
    for day in (0, 1):
        for h, m in times:
            c = (local + timedelta(days=day)).replace(hour=h, minute=m, second=0, microsecond=0)
            if c > local:
                return c
    return None

def launchd(sched):
    r = sched.ctl("print", f"gui/{os.getuid()}/{sched.LABEL}")
    txt = r.stdout if r.returncode == 0 else ""
    g = lambda pat: (re.search(pat, txt).group(1).strip() if re.search(pat, txt) else None)
    runs = g(r"\bruns = (\d+)")
    return {"label": sched.LABEL, "loaded": r.returncode == 0, "plist_exists": sched.PLIST.exists(),
            "state": ("loaded, idle until next slot" if g(r"\bstate = (.+)") == "not running" and r.returncode == 0
                      else g(r"\bstate = (.+)")), "runs": int(runs) if runs is not None else None,
            "last_exit_code": g(r"last exit code = (.+)"),
            "slots_local": [f"{h:02d}:{m:02d}" for h, m in sched.TIMES]}

def log_info(path=LOG):
    if not path.exists():
        return {"exists": False, "last_modified": None, "n_cycle_lines": 0, "errors": []}
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    errs = [l.strip()[:300] for l in lines if re.search(r"Traceback|Error|failed|refused", l)]
    last_json = None
    for l in reversed(lines):
        if l.startswith("{") and l.endswith("}"):
            try:
                last_json = json.loads(l)
                break
            except Exception:
                continue
    return {"exists": True, "last_modified": _iso(datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)),
            "n_lines": len(lines), "n_cycles_logged": sum(1 for l in lines if l.startswith("{")),
            "last_cycle_summary": last_json, "errors": errs[-10:], "tail": lines[-5:]}

def ops_info(path=EXPORT / "ops.json"):
    if not path.exists():
        return None
    o = json.loads(path.read_text())
    labs = {}
    for lab, st in o.get("labs", {}).items():
        errs = st.get("errors", [])
        paused = st.get("paused") if isinstance(st.get("paused"), str) and st.get("paused") else None
        labs[lab] = {"last_run_finished": o.get("finished"), "outcome": "error" if errs else ("paused" if paused else "ok"), "paused": paused,
                     "new_records": st.get("new"), "offered": st.get("offered"), "outcomes_recorded": st.get("outcomes"),
                     "errors": [e[-300:] for e in errs]}
    return {"started": o.get("started"), "finished": o.get("finished"), "ledger_records": o.get("ledger_records"),
            "plugins": labs, "ok": all(v["outcome"] in ("ok", "paused") for v in labs.values())}

def manifest_refreshes(manifests):
    """Latest fetched_at per (sport, source) from the data manifests (provenance of apex.data.fetch)."""
    out = {}
    for m in sorted(manifests.glob("*.jsonl")):
        for l in m.read_text().splitlines():
            if not l:
                continue
            try:
                d = json.loads(l)
            except Exception:
                continue
            k = f"{m.stem}: {d.get('source')}"
            if d.get("fetched_at") and d["fetched_at"] > out.get(k, ""):
                out[k] = d["fetched_at"]
    return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))

def build(now=None, prev=None):
    now = now or datetime.now(timezone.utc)
    sched = _load("apex_ops_schedule", ROOT / "ops" / "schedule.py")
    ld, lg, ops = launchd(sched), log_info(), ops_info()
    prev = prev or {}
    last_ok = (prev.get("last_successful_cycle") or {})
    if ops and ops["ok"]:
        last_ok = {"started": ops["started"], "finished": ops["finished"], "ledger_records": ops["ledger_records"]}
    nxt = next_slot(now, sched.TIMES)
    warnings = []
    if not ld["loaded"]:
        warnings.append(f"LaunchAgent {ld['label']} is not loaded; run `uv run python ops/schedule.py install`")
    if ld["loaded"] and ld["runs"] == 0:
        warnings.append("LaunchAgent loaded but has never run (runs = 0); normal until its first slot")
    fin = _parse(ops["finished"]) if ops else None
    if fin and ld["loaded"] and now - fin > timedelta(hours=STALE_HOURS):
        warnings.append(f"last cycle finished {(now - fin).total_seconds() / 3600:.1f} h ago (> {STALE_HOURS} h)")
    if ops and not ops["ok"]:
        warnings.append("last cycle had plugin errors: " + ", ".join(k for k, v in ops["plugins"].items() if v["outcome"] == "error"))
    for k, v in (ops["plugins"] if ops else {}).items():
        if v.get("paused"):
            warnings.append(f"Source paused by policy: {k}")  # a policy state, not an error
    if not lg["exists"]:
        warnings.append("artifacts/daily.log does not exist yet (the LaunchAgent has not written output)")
    manifests = manifest_refreshes(ROOT / "data" / "manifests")
    ledger_last = None
    try:
        sys.path.insert(0, str(ROOT))
        from apex import ledger
        fs = ledger.forecasts()
        ledger_last = {"records": len(fs), "last_generated_at": fs[-1]["generated_at"] if fs else None,
                       "outcomes": len(ledger.outcomes())}
    except Exception as e:  # noqa: BLE001
        warnings.append(f"ledger unreadable: {e}")
    return {"as_of": _iso(now), "scheduler": ld, "daily_log": lg,
            "last_cycle": ops and {k: ops[k] for k in ("started", "finished", "ledger_records", "ok")},
            "last_successful_cycle": last_ok or None, "plugins": ops["plugins"] if ops else {},
            "errors": (lg["errors"] if lg["exists"] else []) + [f"{k}: {e}" for k, v in (ops["plugins"] if ops else {}).items() for e in v["errors"]],
            "last_data_refresh": manifests, "ledger": ledger_last,
            "next_expected_slot_local": nxt.isoformat() if nxt else None, "warnings": warnings}

def write(now=None):
    path = EXPORT / "health.json"
    prev = json.loads(path.read_text()) if path.exists() else None
    h = build(now, prev)
    EXPORT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(h, indent=1))
    return h

if __name__ == "__main__":
    h = write()
    print(json.dumps({k: h[k] for k in ("as_of", "scheduler", "last_successful_cycle", "next_expected_slot_local", "warnings")}, indent=1))
    print("most recent data refreshes:", *list(h["last_data_refresh"].items())[:5], sep="\n  ")
