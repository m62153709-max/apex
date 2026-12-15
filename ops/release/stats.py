"""Verified repository statistics for the README.

    python ops/release/stats.py                 print the statistics block (markdown)
    python ops/release/stats.py --json          print the raw numbers as JSON
    python ops/release/stats.py --write-readme  replace the text between <!-- STATS:BEGIN --> and <!-- STATS:END -->
    python ops/release/stats.py --check         exit 1 if the README block differs from a fresh computation

Every number is computed from files; nothing is typed by hand. Sources (all read-only):
  research/experiments/*.json         experiment metadata (phase, author status)
  research/audits/<ID>.json           independent audit verdict per experiment
  artifacts/export/leaderboard.json   cross-check of the two sources above
  artifacts/ledger/*.jsonl            forecast ledger: COUNTS ONLY (records, distinct events/dates, per sport)
  artifacts/export/prospective_models.json   per model_version scored sample sizes and the headline win log loss
  tests/ and web/tests/               test counts (pytest collection; static count of web test cases)
The script never writes anywhere except the README block and never touches the ledger.
Sources that are absent (a fresh public clone has no ledger or leaderboard) are reported as "not available".
"""
import argparse, collections, json, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
BEGIN, END = "<!-- STATS:BEGIN -->", "<!-- STATS:END -->"
DESCRIPTIVE_MIN_GAMES = 100  # research/PROTOCOL_HOLDOUT.md section 4: minimum independent games for descriptive calibration
STATUSES = ["Validated", "Replicated", "Inconclusive", "Rejected"]


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def experiments():
    """One row per experiment: id, phase, author status, audit status (or None)."""
    rows = []
    for f in sorted((ROOT / "research" / "experiments").glob("*.json")):
        m = _json(f)
        if not m:
            continue
        a = _json(ROOT / "research" / "audits" / f.name)
        rows.append({"id": m.get("id", f.stem), "phase": int(m.get("phase", 1)), "author": m.get("status"),
                     "audit": a.get("status") if a else None})
    return rows


def experiment_stats(rows):
    by_phase = collections.defaultdict(collections.Counter)
    awaiting = collections.defaultdict(collections.Counter)
    prefix3 = collections.defaultdict(collections.Counter)
    for r in rows:
        key = r["audit"] or "Awaiting audit"
        by_phase[r["phase"]][key] += 1
        if r["audit"] is None:
            awaiting[r["phase"]][r["author"]] += 1
        if r["phase"] == 3:
            prefix3[r["id"].split("-")[0]][key] += 1
    lb = _json(ROOT / "artifacts" / "export" / "leaderboard.json")
    cross = None
    if isinstance(lb, list):
        mine = {r["id"]: (r["phase"], r["audit"] or r["author"]) for r in rows}
        theirs = {x["id"]: (int(x.get("phase", 1)), (x.get("audit") or {}).get("status") or x.get("status")) for x in lb}
        cross = {"leaderboard_entries": len(theirs), "agree": mine == theirs,
                 "differences": sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))[:10]}
    return {"total": len(rows), "by_phase": {p: dict(c) for p, c in sorted(by_phase.items())},
            "awaiting_author_status": {p: dict(c) for p, c in sorted(awaiting.items())},
            "phase3_by_workstream": {k: dict(c) for k, c in sorted(prefix3.items())}, "cross_check": cross}


def _lines(path):
    try:
        return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    except OSError:
        return None


def ledger_stats():
    led = ROOT / "artifacts" / "ledger"
    fc, oc, an = _lines(led / "forecasts.jsonl"), _lines(led / "outcomes.jsonl"), _lines(led / "anchors.jsonl")
    if fc is None:
        return None
    date = lambda r: str(r["event_start"])[:10]
    sports = collections.defaultdict(lambda: {"records": 0, "events": set(), "dates": set()})
    for r in fc:
        s = sports[r["sport"]]
        s["records"] += 1
        s["events"].add(r["event_id"])
        s["dates"].add(date(r))
    out_ids = {o["event_id"] for o in (oc or [])}
    scored = [r for r in fc if r["event_id"] in out_ids]
    verified = None
    try:  # chain verification via the real implementation (read-only on the real ledger)
        sys.path.insert(0, str(ROOT))
        from apex import ledger
        verified = ledger.verify()
    except Exception as e:  # report, do not hide
        verified = f"FAILED: {type(e).__name__}"
    return {
        "records": len(fc), "distinct_events": len({r["event_id"] for r in fc}),
        "distinct_event_dates": len({date(r) for r in fc}),
        "model_versions": len({r["model_version"] for r in fc}),
        "outcome_records": len(oc or []), "events_with_outcome": len(out_ids & {r["event_id"] for r in fc}),
        "scored_forecast_records": len(scored), "scored_event_dates": len({date(r) for r in scored}),
        "anchors": len(an or []), "chain_verified_records": verified,
        "last_generated_utc_date": max(str(r["generated_at"])[:10] for r in fc),
        "per_sport": {k: {"records": v["records"], "events": len(v["events"]), "dates": len(v["dates"])}
                      for k, v in sorted(sports.items())},
    }


def prospective_stats():
    p = _json(ROOT / "artifacts" / "export" / "prospective_models.json")
    if not p:
        return None
    rows = []
    for mv, m in sorted(p["models"].items()):
        t = m.get("targets", {})
        games = max([v["n_games"] for v in t.values()], default=0)
        dates = max([v.get("n_dates") or 0 for v in t.values()], default=0)
        win = t.get("win")
        rows.append({"model": mv, "sport": m["sport"], "records": m["n_forecast_records"], "games": games, "dates": dates,
                     "win_log_loss": round(win["metric"]["value"], 3) if win else None, "win_n": win["n_games"] if win else None})
    return rows


def test_stats():
    out = {"python": None, "web": None}
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                           capture_output=True, text=True, timeout=300)
        m = re.search(r"(\d+) tests? collected", r.stdout) or re.search(r"^(\d+)/\d+ tests collected", r.stdout, re.M)
        out["python"] = int(m.group(1)) if m else len([l for l in r.stdout.splitlines() if "::" in l]) or None
    except Exception:
        pass
    wt = ROOT / "web" / "tests"
    if wt.exists():
        out["web"] = sum(len(re.findall(r"^test\(", f.read_text(), re.M)) for f in wt.glob("*.test.ts"))
    return out


def collect(with_tests=True):
    rows = experiments()
    return {"experiments": experiment_stats(rows), "ledger": ledger_stats(), "prospective_models": prospective_stats(),
            "tests": test_stats() if with_tests else None}


SECTIONS = ["experiments", "crosscheck", "ledger", "prospective", "tests_python", "tests_web"]
NAMES = {1: "I", 2: "II", 3: "III"}


def sec_experiments(s):
    e = s["experiments"]
    if not e["total"]:
        return None
    cols = STATUSES + ["Awaiting audit"]
    out = [f"**Experiments: {e['total']}** (each is one pre-registered comparison against a baseline; audit status is the "
           "independent auditor's verdict, set only after the auditor re-scores the saved predictions).", "",
           "| Phase | Experiments | " + " | ".join(cols) + " |", "|---|--:|" + "--:|" * len(cols)]
    tot = collections.Counter()
    for p, c in e["by_phase"].items():
        tot.update(c)
        out.append(f"| {NAMES.get(p, p)} | {sum(c.values())} | " + " | ".join(str(c.get(k, 0)) for k in cols) + " |")
    out.append(f"| **All** | **{e['total']}** | " + " | ".join(f"**{tot.get(k, 0)}**" for k in cols) + " |")
    if e["awaiting_author_status"]:
        out += ["", "Awaiting audit means the author's status stands and no independent audit file exists yet: " +
                "; ".join(f"Phase {NAMES.get(p, p)}: " + ", ".join(f"{n} {k}" for k, n in sorted(c.items()))
                          for p, c in e["awaiting_author_status"].items()) + "."]
    if e["phase3_by_workstream"]:
        out += ["", "Phase III by workstream (BB basketball, NFL, MLB, TEN tennis, MATH mathematics, INT intelligence): " +
                "; ".join(f"{k} " + ", ".join(f"{n} {st}" for st, n in sorted(c.items()))
                          for k, c in e["phase3_by_workstream"].items()) + "."]
    return "\n".join(out)


def sec_crosscheck(s):
    x = s["experiments"]["cross_check"]
    if x is None:
        return None
    return (f"Cross-check against `artifacts/export/leaderboard.json` ({x['leaderboard_entries']} entries): " +
            ("consistent." if x["agree"] else "MISMATCH for " + ", ".join(x["differences"]) + "."))


def sec_ledger(s):
    L = s["ledger"]
    if L is None:
        return None
    out = [f"**Forecast ledger** (counts only; last record written {L['last_generated_utc_date']} UTC; hash chain "
           f"verified over {L['chain_verified_records']} records; {L['anchors']} anchors):", "",
           f"- {L['records']} forecast **records** = {L['distinct_events']} **distinct events** on {L['distinct_event_dates']} "
           f"**distinct event dates**, from {L['model_versions']} model versions. Records are not independent: one game "
           "produces many player and horizon records.",
           f"- {L['outcome_records']} outcome records; {L['events_with_outcome']} forecast events have a recorded outcome "
           f"({L['scored_forecast_records']} forecast records, on {L['scored_event_dates']} event dates).", "",
           "| Sport | Records | Distinct events | Distinct event dates |", "|---|--:|--:|--:|"]
    out += [f"| {k} | {v['records']} | {v['events']} | {v['dates']} |" for k, v in L["per_sport"].items()]
    return "\n".join(out)


def sec_prospective(s):
    P = s["prospective_models"]
    if not P:
        return None
    out = ["**Prospective performance so far** (scored games = independent games with a recorded outcome; "
           f"{DESCRIPTIVE_MIN_GAMES} games is the protocol minimum even for descriptive calibration, and far more are "
           "needed for any comparative claim):", "",
           "| Model version | Sport | Forecast records | Scored games | Event dates | Win log loss (games) | Reading |",
           "|---|---|--:|--:|--:|---|---|"]
    for r in P:
        ll = f"{r['win_log_loss']:.3f} ({r['win_n']})" if r["win_log_loss"] is not None else "n/a"
        reading = "too few to judge" if r["games"] < DESCRIPTIVE_MIN_GAMES else "descriptive only"
        out.append(f"| `{r['model']}` | {r['sport']} | {r['records']} | {r['games']} | {r['dates']} | {ll} | {reading} |")
    top = max(r["games"] for r in P)
    out += ["", (f"No model has enough scored events for a prospective performance claim: the largest scored sample is {top} "
                 f"independent games, below the {DESCRIPTIVE_MIN_GAMES}-game minimum, and no sample spans more than "
                 f"{max(r['dates'] for r in P)} event date(s).") if top < DESCRIPTIVE_MIN_GAMES else
            "At least one model has reached the descriptive minimum; comparative claims still need the sample sizes in "
            "`research/PROTOCOL_HOLDOUT.md`."]
    return "\n".join(out)


def sec_tests_python(s):
    n = (s["tests"] or {}).get("python")
    return f"**Tests:** {n} Python tests collected (`uv run pytest`)." if n else None


def sec_tests_web(s):
    n = (s["tests"] or {}).get("web")
    return f"**Web tests:** {n} test cases (`cd web && npm test`)." if n else None


def render_sections(s):
    """{section: markdown or None}. None = the sources are absent in this checkout (e.g. a public clone has no ledger)."""
    fn = {"experiments": sec_experiments, "crosscheck": sec_crosscheck, "ledger": sec_ledger,
          "prospective": sec_prospective, "tests_python": sec_tests_python, "tests_web": sec_tests_web}
    return {k: fn[k](s) for k in SECTIONS}


def tag(k, which):
    return f"<!-- stats:{k}:{which} -->"


def assemble(secs, old=None):
    """Join sections with per-section markers. A section that cannot be computed keeps its old text, if any."""
    old = old or {}
    parts = []
    for k in SECTIONS:
        body = secs[k] if secs[k] is not None else old.get(k)
        if body:
            parts.append(f"{tag(k, 'begin')}\n{body.strip()}\n{tag(k, 'end')}")
    return "\n\n".join(parts)


def parse_sections(text):
    return {k: m.group(1).strip() for k in SECTIONS
            if (m := re.search(re.escape(tag(k, "begin")) + r"\n(.*?)\n" + re.escape(tag(k, "end")), text, re.S))}


def current_block():
    if not README.exists():
        return None
    m = re.search(re.escape(BEGIN) + r"(.*?)" + re.escape(END), README.read_text(), re.S)
    return m.group(0) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write-readme", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    s = collect()
    if a.json:
        print(json.dumps(s, indent=1, default=str))
        return 0
    secs = render_sections(s)
    cur = current_block()
    old = parse_sections(cur) if cur else {}
    if a.write_readme:
        if cur is None:
            print(f"README.md has no {BEGIN} ... {END} markers", file=sys.stderr)
            return 2
        new = f"{BEGIN}\n{assemble(secs, old)}\n{END}"
        README.write_text(README.read_text().replace(cur, new))
        print("README statistics block updated" + "".join(f" (kept previous text for '{k}': source unavailable)"
                                                         for k in SECTIONS if secs[k] is None and old.get(k)))
        return 0
    if a.check:
        if cur is None:
            print("README.md has no statistics block", file=sys.stderr)
            return 2
        import difflib
        stale = []
        for k in SECTIONS:
            if secs[k] is None:
                print(f"skipped '{k}': sources not available in this checkout")
                continue
            if old.get(k, "").strip() != secs[k].strip():
                stale.append(k)
                sys.stderr.writelines(difflib.unified_diff(old.get(k, "").splitlines(True), (secs[k] + "\n").splitlines(True),
                                                           f"README:{k}", f"computed:{k}"))
        if stale:
            print(f"README statistics block is STALE in {stale}: run python ops/release/stats.py --write-readme", file=sys.stderr)
            return 1
        print("README statistics block is current")
        return 0
    print("\n\n".join(v for v in secs.values() if v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
