"""Daily NBA research forecast report. Research only: no odds, no wagering language, no recommendations.

    uv run python ops/daily_report.py [--now ISO] [--max-items 8]

Reads (read-only) artifacts/ledger/forecasts.jsonl, artifacts/export/{prospective,ops,health}.json and research/audits/*.json.
Writes artifacts/export/daily_report.json and research/daily/YYYY-MM-DD.md. Never writes the ledger, never runs apex.daily.

SELECTION RULE (conservative; the number selected is whatever passes, never a fixed count, at most --max-items):
  Players (participation forecast, p_play):
    P1 the event starts after `now` and within --window-hours;
    P2 a nba-v3.0-pplay-shadow record exists for the same event and player, with fallback == False;
    P3 the injury report behind it was retrieved no more than 2 h before tip (and not after it), and the shadow record says hours_to_tip <= 2;
    P4 a nba-v2.1 record exists for the same player-event with projected minutes >= MIN_PROJECTED_MINUTES (minutes-history proxy);
    P5 the model frame is not stale: its "results through" date is at most --max-frame-age-hours before `now`.
  Games (margin / win probability): a nba-v2.1 game record for the event with G1 = P1, a report retrieved within 2 h before tip with both teams
    covered, G5 = P5, at most MAX_GAMES. No v3.0 shadow exists for games, so none is claimed.
  Any failure of the ledger hash chain makes the whole report "insufficient_evidence".
  Ranking: information content, the binary entropy (bits) of the primary probability (shadow p_play for players, p_home for games);
  ties broken by cross-model disagreement. Nothing is ranked by edge, value, or any market quantity.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = 1
V21, V30, V20 = "nba-v2.1", "nba-v3.0-pplay-shadow", "nba-v2.0"
FRESH_HOURS = 2.0
MIN_PROJECTED_MINUTES = 10.0
MAX_GAMES = 3
TOO_FEW = 50          # scored games/records below this: "too few to judge"
AGREE, DISAGREE = 0.05, 0.10
DISCLAIMER = ("Research forecasts from the APEX ledger. Not betting advice; no odds are used or implied. "
              "No model here is Validated; only the independent auditor can mark a model Validated.")


def _ts(s):
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _hours(a, b):
    return None if a is None or b is None else (a - b).total_seconds() / 3600


def _r(x, d=3):
    return None if x is None else round(float(x), d)


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _read_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def entropy_bits(p):
    if p is None or p <= 0 or p >= 1:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def agreement(ps):
    """Status of a set of probabilities (None entries ignored)."""
    v = [p for p in ps if p is not None]
    if len(v) < 2:
        return {"status": "single model", "spread": None}
    s = max(v) - min(v)
    return {"status": "agree" if s <= AGREE else "disagree" if s > DISAGREE else "mild disagreement", "spread": _r(s, 4)}


def audit_info(audits_dir, exp_id):
    """Status plus parsed effect size and CI (text of the audit's own checks; null when not parseable)."""
    a = _json(Path(audits_dir) / f"{exp_id}.json")
    if not a:
        return {"id": exp_id, "status": "no audit record", "effect": None, "ci95": None, "ece": None, "note": None}
    txt = " ".join(a.get("checks", []))
    m = re.search(r"deployed Phase II xgb: (-?\d+\.\d+) \[(-?\d+\.\d+),(-?\d+\.\d+)\]", txt)
    e = re.search(r"ECE hb_xgb (\d+\.\d+), Phase II xgb (\d+\.\d+)", txt)
    return {"id": exp_id, "status": a.get("status", "unknown"),
            "effect": float(m.group(1)) if m else None, "ci95": [float(m.group(2)), float(m.group(3))] if m else None,
            "effect_note": "log-loss change versus the deployed Phase II model on previously seen seasons; negative is better" if m else None,
            "ece": float(e.group(1)) if e else None, "ece_phase2": float(e.group(2)) if e else None,
            "note": "Seen seasons; not clean evidence. Not Validated." if a.get("status") != "Validated" else None}


def results_through(rec):
    m = re.search(r"(?:Results|Final scores) through (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z?)", rec.get("data_completeness", ""))
    return _ts(m.group(1)) if m else None


def report_time(rec):
    """When the injury report behind a record was retrieved/published (UTC) or None."""
    f = rec.get("factors")
    if isinstance(f, dict):
        s = f.get("injury_snapshot")
        if isinstance(s, dict):
            s = s.get("injury_snapshot", s)
            t = _ts(s.get("retrieved_at")) if isinstance(s, dict) else None
            if t:
                return t
    for l in rec.get("limitations", []):
        m = re.search(r'"retrieved_at": "([^"]+)"', str(l))
        if m:
            return _ts(m.group(1))
    m = re.search(r"injury report (?:published )?(\d{4}-\d{2}-\d{2}T[\d:+\-]+)", rec.get("data_completeness", ""))
    return _ts(m.group(1)) if m else None


def prospective_note(pros, model, sport, target):
    n = 0
    ll = []
    for s in (pros or {}).get("summary", []):
        if s.get("sport") == sport and s.get("model_version") == model and s.get("target") == target:
            n += int(s.get("n", 0))
            if s.get("log_loss") is not None:
                ll.append((s["n"], s["log_loss"]))
    res = {"model_version": model, "target": target, "n_scored": n, "log_loss": _r(sum(a * b for a, b in ll) / sum(a for a, _ in ll)) if ll else None}
    res["language"] = (f"No scored prospective {target} forecasts for {model} yet; nothing to judge." if n == 0 else
                       f"{n} scored prospective {target} records for {model}; too few to judge." if n < TOO_FEW else
                       f"{n} scored prospective {target} records for {model}; still a small sample, read intervals not point values.")
    return res


def _latest(recs, now):
    """Latest vintage (by generated_at, not after now) per (event_id, model_version)."""
    out = {}
    for r in recs:
        g = _ts(r.get("generated_at"))
        if g is None or g > now:
            continue
        k = (r["event_id"], r["model_version"])
        if k not in out or g > _ts(out[k]["generated_at"]):
            out[k] = r
    return out


def build_report(ledger_dir, export_dir, audits_dir, now=None, max_items=8, window_hours=36.0, max_frame_age_hours=48.0):
    now = now or datetime.now(timezone.utc)
    fpath = Path(ledger_dir) / "forecasts.jsonl"
    allrecs = _read_jsonl(fpath)
    chain_ok, chain_err = True, None
    try:
        from apex import ledger
        ledger.verify(fpath)
    except Exception as e:  # noqa: BLE001
        chain_ok, chain_err = False, str(e)
    nba = [r for r in allrecs if r.get("sport") == "nba"]
    latest = _latest(nba, now)
    pros = _json(Path(export_dir) / "prospective.json")
    ops = _json(Path(export_dir) / "ops.json") or {}
    paused = ((ops.get("labs") or {}).get("basketball") or {}).get("paused")
    newest_gen = max((_ts(r["generated_at"]) for r in nba if _ts(r.get("generated_at"))), default=None)
    frames = [results_through(r) for r in nba if _ts(r.get("generated_at")) and _ts(r["generated_at"]) <= now]
    frame = max((t for t in frames if t), default=None)
    frame_age = _hours(now, frame)
    b19, b09 = audit_info(audits_dir, "BB-E19"), audit_info(audits_dir, "BB-E09")

    excluded, examples, cands = {}, {}, []

    def skip(reason, desc):
        excluded[reason] = excluded.get(reason, 0) + 1
        examples.setdefault(reason, desc)

    # player candidates: one per (event, player) that has a shadow record of any vintage
    for (eid, mv), sh in sorted(latest.items()):
        if mv != V30 or sh.get("kind") != "player":
            continue
        desc = sh.get("description", eid)
        tip = _ts(sh["event_start"])
        v21 = latest.get((eid, V21))
        v20 = latest.get((eid, V20))
        sf = sh.get("factors") or {}
        if tip is None or tip <= now:
            skip("event already started or start unreadable", desc); continue
        if _hours(tip, now) > window_hours:
            skip(f"event more than {window_hours:g} h away", desc); continue
        if sf.get("fallback") is not False or sf.get("model_source") == "error":
            skip("shadow record is a fallback", desc); continue
        rt = report_time(sh)
        h_report = _hours(tip, rt)
        if rt is None or h_report is None or not (0 <= h_report <= FRESH_HOURS) or (sf.get("hours_to_tip") is not None and sf["hours_to_tip"] > FRESH_HOURS):
            skip(f"no injury report within {FRESH_HOURS:g} h of tip", desc); continue
        mins = ((v21 or {}).get("factors") or {}).get("projected_minutes")
        if v21 is None or mins is None or mins < MIN_PROJECTED_MINUTES:
            skip("no nba-v2.1 record or too little minutes history (projected minutes)", desc); continue
        if frame_age is None or frame_age > max_frame_age_hours:
            skip(f"model frame stale (results more than {max_frame_age_hours:g} h old)", desc); continue
        cands.append(player_item(sh, v21, v20, now, tip, rt, frame, pros, b19, b09))

    games = []
    for (eid, mv), g in sorted(latest.items()):
        if mv != V21 or g.get("kind", "game") != "game":
            continue
        tip, desc = _ts(g["event_start"]), g.get("description", eid)
        rt = report_time(g)
        if tip is None or tip <= now:
            skip("game already started or start unreadable", desc); continue
        if _hours(tip, now) > window_hours:
            skip(f"game more than {window_hours:g} h away", desc); continue
        h = _hours(tip, rt)
        if rt is None or h is None or not (0 <= h <= FRESH_HOURS) or "both teams covered: True" not in g.get("data_completeness", ""):
            skip(f"game: no report within {FRESH_HOURS:g} h of tip covering both teams", desc); continue
        if frame_age is None or frame_age > max_frame_age_hours:
            skip(f"game: model frame stale (results more than {max_frame_age_hours:g} h old)", desc); continue
        games.append(game_item(g, latest.get((eid, V20)), now, tip, rt, frame, pros))
    games.sort(key=lambda x: (-x["information_bits"], x["event_id"]))
    pool = cands + games[:MAX_GAMES]
    pool.sort(key=lambda x: (-x["information_bits"], -(x["model_agreement"]["spread"] or 0), x["event_id"]))
    chosen = pool[:max_items]

    reasons = []
    if not chain_ok:
        reasons.append(f"ledger hash chain failed verification: {chain_err}")
        chosen = []
    if not chosen:
        reasons.append("no NBA forecast passed every selection gate")
        reasons += [f"{n} excluded: {r} (e.g. {examples[r]})" for r, n in sorted(excluded.items(), key=lambda kv: -kv[1])]
        if not nba:
            reasons.append("the ledger holds no NBA forecasts")
    if paused:
        reasons.append("NBA data source is paused; new games, lineups and outcomes are not arriving: " + str(paused)[:200])
    if frame_age is not None and frame_age > max_frame_age_hours:
        reasons.append(f"model frame is {frame_age:.1f} h old (limit {max_frame_age_hours:g} h)")
    return {
        "schema_version": SCHEMA, "sport": "nba", "synthetic": False,
        "generated_at": now.isoformat(), "report_date": now.date().isoformat(),
        "status": "ok" if chosen else "insufficient_evidence",
        "status_reasons": reasons, "disclaimer": DISCLAIMER,
        "selection_rule": {
            "max_items": max_items, "window_hours": window_hours, "report_within_hours_of_tip": FRESH_HOURS,
            "max_frame_age_hours": max_frame_age_hours, "min_projected_minutes": MIN_PROJECTED_MINUTES, "max_games": MAX_GAMES,
            "too_few_to_judge_below": TOO_FEW,
            "text": ["Number selected is whatever passes the gates, never fixed; at most max_items.",
                     "Players: upcoming; non-fallback nba-v3.0-pplay-shadow record; injury report retrieved <= 2 h before tip; nba-v2.1 record with projected minutes >= 10 (minutes-history proxy); model frame not stale.",
                     "Games: upcoming nba-v2.1 game record with a report <= 2 h before tip covering both teams and a fresh frame; at most 3 games.",
                     "Ranked by information content (binary entropy of the primary probability), tie-break by cross-model disagreement. Not ranked by edge or any market quantity.",
                     "A failed ledger hash chain voids the report."]},
        "data_status": {
            "ledger_chain_ok": chain_ok, "n_nba_forecast_records": len(nba),
            "newest_nba_forecast_generated_at": newest_gen.isoformat() if newest_gen else None,
            "newest_nba_forecast_age_hours": _r(_hours(now, newest_gen), 1),
            "model_frame_results_through": frame.isoformat() if frame else None, "model_frame_age_hours": _r(frame_age, 1),
            "source_paused": paused or None},
        "candidates_considered": len(cands) + len(games) + sum(excluded.values()),
        "excluded_by_reason": excluded,
        "forecasts": chosen,
        "limitations": ["Participation and minutes depend on late news the injury report may not contain.",
                        "Intervals on probabilities are approximate: model spread widened by the audited ECE, not a statistical CI.",
                        "Audit evidence comes from previously examined seasons; the prospective record is small.",
                        "Retrospective audit effect sizes do not transfer automatically to forecasts made at a different horizon."],
    }


def _interval_p(ps, ece):
    v = [p for p in ps if p is not None]
    band = ece if ece is not None else 0.05
    return [_r(max(0.0, min(v) - band), 3), _r(min(1.0, max(v) + band), 3)]


def _q(d, k):
    q = (d or {}).get(k)
    if not isinstance(q, dict):
        return None
    return {"mean": q.get("mean"), "q05": q.get("q05"), "q25": q.get("q25"), "q50": q.get("q50"), "q75": q.get("q75"), "q95": q.get("q95")}


def player_item(sh, v21, v20, now, tip, rt, frame, pros, b19, b09):
    d21, f21, fs = v21["distribution"], v21.get("factors") or {}, sh.get("factors") or {}
    p30, p21 = sh["distribution"].get("p_play"), d21.get("p_play")
    bench = (v20 or {}).get("distribution", {}).get("p_play")
    src = "nba-v2.0" if bench is not None else "Phase II xgb recorded inside the shadow record"
    if bench is None:
        bench = fs.get("p_play_phase2")
    ps = [p30, p21, bench]
    ece = b19.get("ece")
    pm = f21.get("projected_minutes")
    name = sh.get("description", "").split(" (")[0]
    inj = f21.get("injury_status") or "not listed"
    outcome = "Likely to play" if (p30 or 0) >= 0.5 else "More likely not to play"
    return {
        "kind": "player", "event_id": sh["event_id"], "description": sh.get("description"), "event_start": sh["event_start"],
        "hours_to_tip": _r(_hours(tip, now), 2),
        "expected_outcome": f"{outcome}; median minutes {_r((d21.get('min') or {}).get('q50'), 1)} if he plays (projected {pm}).",
        "probability": {"target": "plays (participation)", "primary_model": V30, "value": _r(p30, 4), "interval95_approx": _interval_p(ps, ece),
                        "interval_basis": "min/max across the three models, widened by the audited ECE; approximate, not a CI"},
        "distributions_if_plays": {k: _q(d21, k) for k in ("min", "pts", "reb", "ast", "pra") if _q(d21, k)},
        "distribution_model": V21, "information_bits": _r(entropy_bits(p30), 4),
        "model_agreement": {"nba-v2.1": _r(p21, 4), "nba-v3.0-shadow": _r(p30, 4), "benchmark": _r(bench, 4), "benchmark_source": src, **agreement(ps)},
        "evidence": {"v3.0_shadow_component": b19, "v2.1_participation_component": b09,
                     "v2.1_component_audit_status": f21.get("component_audit_status"),
                     "summary": f"BB-E19 {b19['status']}: effect {b19['effect']} [{b19['ci95'][0]}, {b19['ci95'][1]}] log loss vs Phase II (seen seasons); BB-E09 {b09['status']}." if b19.get("effect") is not None else f"BB-E19 {b19['status']}; effect not parseable."},
        "context": {"injury_status": inj, "report_retrieved_at": rt.isoformat(), "report_hours_before_tip": _r(_hours(tip, rt), 2),
                    "team_report_submitted": f21.get("team_report_submitted"), "teammates_out_new_vacated_minutes": f21.get("teammate_new_vacated_minutes"),
                    "projected_minutes": pm},
        "freshness": {"report_age_hours_now": _r(_hours(now, rt), 2), "model_frame_results_through": frame.isoformat() if frame else None,
                      "model_frame_age_hours": _r(_hours(now, frame), 1), "forecast_generated_at": sh["generated_at"],
                      "forecast_age_hours": _r(_hours(now, _ts(sh["generated_at"])), 2), "data_completeness": sh.get("data_completeness")},
        "calibration": {"source": "BB-E19 audit (retrospective, seen seasons)", "ece": ece, "ece_phase2": b19.get("ece_phase2"),
                        "note": "Not prospective calibration."},
        "prospective": [prospective_note(pros, V21, "nba", "p_play"), prospective_note(pros, V30, "nba", "p_play")],
        "limitations": [l for l in (sh.get("limitations") or []) if "betting" not in l.lower()][:4] + ["Not Validated; shadow model, never user-facing as a recommendation."],
    }


def game_item(g, v20, now, tip, rt, frame, pros):
    d = g["distribution"]
    p, b = d.get("p_home"), ((v20 or {}).get("distribution") or {}).get("p_home")
    ps = [p, b]
    sd = d.get("margin_sd")
    desc = g.get("description", "")
    return {
        "kind": "game", "event_id": g["event_id"], "description": desc, "event_start": g["event_start"], "hours_to_tip": _r(_hours(tip, now), 2),
        "expected_outcome": f"Expected home margin {_r(d.get('margin_mean'), 1)} points (home win probability {_r(p, 3)}).",
        "probability": {"target": "home win", "primary_model": V21, "value": _r(p, 4),
                        "interval95_approx": _interval_p(ps, 0.05), "interval_basis": "model spread widened by 0.05 (no audited ECE for this target); approximate, not a CI"},
        "distributions_if_plays": {},
        "margin": {"mean": d.get("margin_mean"), "sd": sd, "q05": d.get("margin_q05"), "q95": d.get("margin_q95"),
                   "interval90": [d.get("margin_q05"), d.get("margin_q95")]},
        "total": {"mean": d.get("total_mean"), "sd": d.get("total_sd")},
        "distribution_model": V21, "information_bits": _r(entropy_bits(p), 4),
        "model_agreement": {"nba-v2.1": _r(p, 4), "nba-v3.0-shadow": None, "benchmark": _r(b, 4), "benchmark_source": V20 if b is not None else "none recorded",
                            "shadow_note": "No v3.0 shadow exists for game targets.", **agreement(ps)},
        "evidence": {"summary": "; ".join(l for l in g.get("limitations", []) if "audit" in l.lower())[:300] or "see ledger limitations",
                     "v2.1_component_audit_status": None},
        "context": {"injury_status": "team-level injury report (both teams covered)", "report_retrieved_at": rt.isoformat(),
                    "report_hours_before_tip": _r(_hours(tip, rt), 2), "teammates_out_new_vacated_minutes": None},
        "freshness": {"report_age_hours_now": _r(_hours(now, rt), 2), "model_frame_results_through": frame.isoformat() if frame else None,
                      "model_frame_age_hours": _r(_hours(now, frame), 1), "forecast_generated_at": g["generated_at"],
                      "forecast_age_hours": _r(_hours(now, _ts(g["generated_at"])), 2), "data_completeness": g.get("data_completeness")},
        "calibration": {"source": "none audited for this target at this horizon", "ece": None, "ece_phase2": None, "note": None},
        "prospective": [prospective_note(pros, V21, "nba", "win"), prospective_note(pros, V20, "nba", "win")],
        "limitations": [l for l in (g.get("limitations") or []) if "betting" not in l.lower()][:4],
    }


def render_md(rep):
    L = [f"# NBA daily research forecast report, {rep['report_date']}", "", f"Generated {rep['generated_at']}. {rep['disclaimer']}", ""]
    ds = rep["data_status"]
    L += ["## Data status", "",
          f"- Ledger chain verified: {ds['ledger_chain_ok']}; NBA forecast records: {ds['n_nba_forecast_records']}",
          f"- Newest NBA forecast: {ds['newest_nba_forecast_generated_at']} ({ds['newest_nba_forecast_age_hours']} h ago)",
          f"- Model frame results through: {ds['model_frame_results_through']} ({ds['model_frame_age_hours']} h old)",
          f"- Source paused: {ds['source_paused'] or 'no'}", ""]
    L += [f"## Status: {rep['status'].replace('_', ' ')}", ""]
    if rep["status"] != "ok":
        L += ["Insufficient evidence for any forecast today. Reasons:", ""] + [f"- {r}" for r in rep["status_reasons"]] + [""]
    elif rep["status_reasons"]:
        L += ["Caveats:", ""] + [f"- {r}" for r in rep["status_reasons"]] + [""]
    for i, f in enumerate(rep["forecasts"], 1):
        p, ag, fr = f["probability"], f["model_agreement"], f["freshness"]
        L += [f"## {i}. {f['description']} ({f['kind']})", "",
              f"- Tip: {f['event_start']} ({f['hours_to_tip']} h away). Expected outcome: {f['expected_outcome']}",
              f"- {p['target']}: {p['value']} (approx. interval {p['interval95_approx'][0]} to {p['interval95_approx'][1]}; {p['interval_basis']})",
              f"- Model agreement: v2.1 {ag['nba-v2.1']}, v3.0 shadow {ag['nba-v3.0-shadow']}, benchmark {ag['benchmark']} -> {ag['status']} (spread {ag['spread']})",
              f"- Evidence: {f['evidence']['summary']}",
              f"- Context: {json.dumps(f['context'])}",
              f"- Freshness: report {fr['report_age_hours_now']} h old, frame {fr['model_frame_age_hours']} h old",
              f"- Calibration: {f['calibration']}",
              "- Prospective: " + " ".join(x["language"] for x in f["prospective"]),
              "- Limitations: " + "; ".join(f["limitations"]), ""]
    L += ["## Selection rule", ""] + [f"- {t}" for t in rep["selection_rule"]["text"]] + ["", "## Limitations", ""] + [f"- {t}" for t in rep["limitations"]]
    return "\n".join(L) + "\n"


def write(rep, export_dir, md_dir):
    export_dir, md_dir = Path(export_dir), Path(md_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "daily_report.json").write_text(json.dumps(rep, indent=1))
    md = md_dir / f"{rep['report_date']}.md"
    md.write_text(render_md(rep))
    return md


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--now"); ap.add_argument("--max-items", type=int, default=8)
    ap.add_argument("--window-hours", type=float, default=36.0); ap.add_argument("--max-frame-age-hours", type=float, default=48.0)
    ap.add_argument("--ledger-dir", default=str(ROOT / "artifacts" / "ledger")); ap.add_argument("--export-dir", default=str(ROOT / "artifacts" / "export"))
    ap.add_argument("--audits-dir", default=str(ROOT / "research" / "audits")); ap.add_argument("--md-dir", default=str(ROOT / "research" / "daily"))
    a = ap.parse_args(argv)
    rep = build_report(a.ledger_dir, a.export_dir, a.audits_dir, _ts(a.now) if a.now else None, a.max_items, a.window_hours, a.max_frame_age_hours)
    md = write(rep, a.export_dir, a.md_dir)
    print(f"{rep['status']}: {len(rep['forecasts'])} forecast(s); wrote {md}")


if __name__ == "__main__":
    main()
