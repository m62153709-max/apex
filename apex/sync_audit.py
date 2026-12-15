"""Stamp auditor verdicts onto lab-written sport exports. Run after any lab export: `python -m apex.sync_audit`."""
import json
from . import EXPORT
from .scoring import audit_record

NOTE = "Hypothesis statuses are the authoring lab's own and were not individually audited."

def main():
    for f in sorted((EXPORT / "sports").glob("*.json")):
        d = json.loads(f.read_text())
        for t in d.get("tables", []):
            cols = [str(c).lower() for c in t["columns"]]
            idc = next((i for i, c in enumerate(cols) if c in ("id", "experiment")), None)
            stc = next((i for i, c in enumerate(cols) if c in ("status", "author_status", "audit status")), None)
            if idc is None or stc is None:
                continue
            if "hypothes" in t["title"].lower():
                if NOTE not in (t.get("note") or ""):
                    t["note"] = f"{t.get('note') or ''} {NOTE}".strip()
                continue
            audits = [audit_record(str(r[idc])) for r in t["rows"]]
            if any(audits):
                for r, a in zip(t["rows"], audits):
                    r[stc] = a["status"] if a else f"{r[stc]} (unaudited)"
                t["columns"][stc] = "audit status"
        d["limitations"] = [x for x in d.get("limitations", []) if x != "Experiments are Preliminary and unaudited"]
        line = "Audit verdicts per experiment are in research/audits/ and apply to backtests only, not to the simulator."
        if line not in d["limitations"]:
            d["limitations"].append(line)
        f.write_text(json.dumps(d, indent=1))
        print("synced", f.name)

if __name__ == "__main__":
    main()
