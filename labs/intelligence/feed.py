"""artifacts/export/intelligence.json built from the pre-game archive (labs.intelligence.prospective).

uv run python -m labs.intelligence.feed
"""
import json
from datetime import datetime, timedelta, timezone

from apex import AUDITS, EXPORT

from .prospective import OUT, parse_ts

NOTABLE = {"Out", "Doubtful", "Questionable", "Probable"}
TESTED = {"NBA": "official report features tested over Elo (INT-E03/E04: Replicated at about half the lab effect)",
          "NFL": "official designations tested over Elo (INT-E01/E02: audit Inconclusive, overlaps with starting QB)"}


def read(name):
    p = OUT / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l] if p.exists() else []


def by_snapshot(rows, source, sport):
    """(latest rows, previous rows) of one source."""
    rows = [r for r in rows if r["source"] == source and r["sport"] == sport]
    stamps = sorted({r["snapshot"] for r in rows})
    pick = lambda k: [r for r in rows if len(stamps) >= k and r["snapshot"] == stamps[-k]]
    return pick(1), pick(2)


def export():
    now = datetime.now(timezone.utc)
    items = []
    upcoming = lambda r: r["event_start"] and now < parse_ts(r["event_start"]) <= now + timedelta(days=7)

    def add(r, headline, kind, cred, corr, variables, evidence, sort=0):
        items.append((sort, {
            "sport": r["sport"], "headline": headline, "source": r["source"], "url": r["url"],
            "published_at": r["published_at"], "event_time": r["event_start"], "retrieved_at": r["retrieved_at"],
            "kind": kind, "credibility": cred, "corroboration": corr, "affected_variables": variables,
            "validated_signal": False, "evidence_note": evidence, "event": r["event"]}))

    inj = read("injuries")
    official = {"NBA": "NBA official injury report", "NFL": "nflverse injuries (official NFL report)"}
    wl = ["win_probability", "margin", "total"]
    for sport, src in official.items():
        off, off_prev = by_snapshot(inj, src, sport)
        espn, _ = by_snapshot(inj, "ESPN injuries", sport)
        other = {r["player"]: r["status"] for r in espn}
        prev = {(r["event"], r["player"]): r["status"] for r in off_prev}
        for r in off:
            if not upcoming(r) or r["status"] not in NOTABLE:
                continue
            o = other.get(r["player"])
            # ESPN's coarse "Day-To-Day" neither confirms nor contradicts an official designation
            corr = "corroborated" if o == r["status"] else "single" if o in (None, "Day-To-Day", "Active") and not (
                o == "Active" and r["status"] == "Out") else "conflict"
            old = prev.get((r["event"], r["player"]))
            change = f" (changed from {old})" if old and old != r["status"] else ""
            why = (r["detail"] or {}).get("reason") or (r["detail"] or {}).get("injury") or ""
            add(r, f"{r['team']}: {r['player']} listed {r['status']}{change}. {why}".strip(), "official", "high", corr,
                wl, TESTED[sport], 3 if change else 2)
        late = [r for r in off if r["status"] == "NOT YET SUBMITTED" and upcoming(r)]
        if late:
            add(late[0], f"Reports not yet submitted: {', '.join(r['team'] for r in late)}.", "official", "high",
                "single", ["data_completeness"], "completeness flag, not a signal", 2)
        # aggregator-only items: players the official source does not list
        listed = {r["player"] for r in off}
        for r in espn:
            if upcoming(r) and r["player"] not in listed and r["status"] in ("Out", "Doubtful", "Questionable") \
                    and r["published_at"] and now - parse_ts(r["published_at"]) < timedelta(days=4):
                add(r, f"{r['team']}: {r['player']} shown {r['status']} by ESPN (not in the official report).",
                    "reporting", "medium", "single", wl, "aggregator status; not tested", 1)

    starters = read("starters")
    cur, _ = by_snapshot(starters, "NBA.com daily lineups", "NBA")
    games = {}
    for r in cur:
        if upcoming(r) and (r["detail"] or {}).get("position"):
            games.setdefault((r["event"], r["team"]), []).append(r)
    for (_, team), rs in games.items():
        st = "Confirmed" if all(r["status"] == "Confirmed" for r in rs) else "Expected"
        add(rs[0], f"{team} {st.lower()} starters: {', '.join(r['player'] for r in rs[:5])}.", "lineup",
            "high" if st == "Confirmed" else "medium", "single", ["starting_lineup", "minutes"],
            "not tested; no leakage-safe historical archive of lineup timestamps", 1)

    wx = read("weather")
    cur, _ = by_snapshot(wx, "Open-Meteo forecast", "NFL")
    for r in cur:
        if upcoming(r):
            d = r["detail"]
            add(r, f"Forecast for {r['event'].split('_', 2)[2].replace('_', ' at ')} ({d['stadium']}): {d['temp_f']}F, "
                   f"wind {d['wind_mph']} mph (gusts {d['gust_mph']}), max precipitation chance {d['precip_prob']}%, "
                   f"{d['lead_hours'] / 24:.1f} days ahead.", "weather",
                "high" if d["lead_hours"] <= 48 else "medium" if d["lead_hours"] <= 168 else "low", "single",
                ["total", "passing_efficiency", "field_goal_accuracy"],
                "forecast-weather totals experiment: see INT-E05", 1)

    for r in read("transactions"):
        if r["published_at"] and now - parse_ts(r["published_at"]) < timedelta(days=3):
            add(r, f"{r['team']}: {r['detail']}", "transaction", "medium", "single", ["roster"], "not tested", 0)

    items.sort(key=lambda x: (x[0], x[1]["published_at"] or x[1]["retrieved_at"]), reverse=True)
    items = [dict(id=f"INT-I{n:04d}", **x[1]) for n, x in enumerate(items[:300], 1)]
    log = read("collector_log")
    audit = {}
    for p in AUDITS.glob("INT-E*.json"):
        audit[p.stem] = json.loads(p.read_text()).get("status")
    out = {
        "as_of": now.isoformat(),
        "archive": {"dir": "data/processed/pregame", "snapshots": len(log),
                    "first_snapshot": log[0]["snapshot"] if log else None,
                    "last_snapshot": log[-1]["snapshot"] if log else None,
                    "last_rows": log[-1]["rows"] if log else {}, "last_errors": log[-1]["errors"] if log else {}},
        "monid": {"available": True, "note": "Only $0 TinyFish endpoints have ever been run. No paid run. See "
                                             "research/reports/monid_inventory.md."},
        "signal_validation": [
            {"signal": "NBA official injury report", "status": "INT-E03/E04; audit: " + str(audit.get("INT-E03"))},
            {"signal": "NFL official final injury report", "status": "INT-E01/E02; audit: " + str(audit.get("INT-E01"))},
            {"signal": "weather forecasts (NFL totals)", "status": "INT-E05, see research/reports/intelligence_phase2.md"},
            {"signal": "late NBA status changes", "status": "INT-E06, see research/reports/intelligence_phase2.md"},
            {"signal": "NFL quarterback knowledge", "status": "INT-E07, see research/reports/intelligence_phase2.md"},
            {"signal": "beat reporting, speculation, social", "status": "not tested"}],
        "validated_signal_meaning": "true only after the independent auditor marks the supporting experiment Validated; "
                                    "none of the items here is such a signal",
        "items": items}
    EXPORT.mkdir(parents=True, exist_ok=True)
    (EXPORT / "intelligence.json").write_text(json.dumps(out, indent=1))
    return len(items)


if __name__ == "__main__":
    print(export(), "items")
