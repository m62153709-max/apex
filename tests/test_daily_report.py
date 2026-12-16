"""Daily report generator: temp ledger only, never artifacts/ledger."""
import importlib.util, json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest
from apex import ledger as L

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("daily_report", ROOT / "ops" / "daily_report.py")
D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
iso = lambda t: t.isoformat()


def player(mv, eid, tip, gen, p, snap, hours=1.0, fallback=False, minutes=28.0, results=NOW - timedelta(hours=9)):
    f = {"injury_snapshot": {"injury_snapshot": {"retrieved_at": iso(snap)}}, "hours_to_tip": hours, "fallback": fallback,
         "p_play_phase2": p - 0.02} if "shadow" in mv else {"injury_snapshot": {"retrieved_at": iso(snap)}, "projected_minutes": minutes,
         "injury_status": "Questionable", "teammate_new_vacated_minutes": -4.0, "team_report_submitted": True}
    d = {"p_play": p} if "shadow" in mv else {"p_play": p, "min": {"mean": 27, "q05": 18, "q25": 24, "q50": 27, "q75": 31, "q95": 36}}
    return {"event_id": eid, "sport": "nba", "kind": "player", "model_version": mv, "event_start": iso(tip), "description": "Test Player (A) vs B",
            "generated_at": iso(gen), "information_cutoff": iso(gen), "horizon": "T-2h", "distribution": d, "factors": f, "limitations": ["Research forecast, not betting advice", "x"],
            "data_completeness": f"Results through {results.strftime('%Y-%m-%dT%H:%MZ')} tip-offs.", "assumptions": [], "missing_information": [],
            "experiment_id": "BB-E19", "information_cutoff_": None}


def make(tmp_path, recs):
    led = tmp_path / "ledger"; led.mkdir()
    L._append_many(led / "forecasts.jsonl", recs, L._key)
    exp = tmp_path / "export"; exp.mkdir()
    aud = tmp_path / "audits"; aud.mkdir()
    (aud / "BB-E19.json").write_text(json.dumps({"status": "Replicated", "checks": ["Against the deployed Phase II xgb: -0.01288 [-0.01420,-0.01151]; x", "ECE hb_xgb 0.0047, Phase II xgb 0.0069, y"]}))
    (aud / "BB-E09.json").write_text(json.dumps({"status": "Replicated", "checks": []}))
    return led, exp, aud


def run(tmp_path, recs, **kw):
    led, exp, aud = make(tmp_path, recs)
    before = (led / "forecasts.jsonl").read_bytes()
    rep = D.build_report(led, exp, aud, NOW, **kw)
    assert (led / "forecasts.jsonl").read_bytes() == before, "ledger must stay byte-identical"
    return rep, exp


def pair(tip, p30=0.6, p21=0.62, **kw):
    gen = tip - timedelta(hours=1, minutes=-30) if False else NOW - timedelta(minutes=20)
    snap = tip - timedelta(hours=1)
    return [player("nba-v2.1", "e1:p1", tip, gen, p21, snap, **kw), player("nba-v3.0-pplay-shadow", "e1:p1", tip, gen, p30, snap, **{k: v for k, v in kw.items() if k in ("fallback", "hours")})]


def test_selects_supported_player(tmp_path):
    rep, exp = run(tmp_path, pair(NOW + timedelta(hours=1.5)))
    assert rep["status"] == "ok" and len(rep["forecasts"]) == 1
    f = rep["forecasts"][0]
    assert f["model_agreement"]["status"] == "agree" and f["evidence"]["v3.0_shadow_component"]["effect"] == -0.01288
    assert f["calibration"]["ece"] == 0.0047 and "No scored prospective" in f["prospective"][0]["language"]
    lo, hi = f["probability"]["interval95_approx"]; assert lo < 0.6 < hi
    import re; assert not re.search(r"\b(bet|bets|betting|odds|wager)\b", json.dumps({k: v for k, v in f.items() if k != "limitations"}).lower())
    md = D.render_md(rep); assert "Selection rule" in md


def test_insufficient_when_report_not_fresh(tmp_path):
    tip = NOW + timedelta(hours=5)
    recs = pair(tip)
    recs = [{**r, "factors": {**r["factors"], "injury_snapshot": {"injury_snapshot": {"retrieved_at": iso(tip - timedelta(hours=6))}}}} for r in recs]
    rep, _ = run(tmp_path, recs)
    assert rep["status"] == "insufficient_evidence" and rep["forecasts"] == []
    assert any("within 2 h of tip" in r for r in rep["status_reasons"])


def test_fallback_shadow_and_low_minutes_and_stale_frame_excluded(tmp_path):
    tip = NOW + timedelta(hours=1.5)
    assert run(tmp_path / "a", pair(tip, fallback=True))[0]["status"] == "insufficient_evidence" if (tmp_path / "a").mkdir() is None else 0
    (tmp_path / "b").mkdir(); assert run(tmp_path / "b", pair(tip, minutes=3.0))[0]["status"] == "insufficient_evidence"
    (tmp_path / "c").mkdir(); rep = run(tmp_path / "c", pair(tip), max_frame_age_hours=2.0)[0]
    assert rep["status"] == "insufficient_evidence" and any("frame" in r for r in rep["status_reasons"])


def test_max_items_and_ranking_by_information(tmp_path):
    tip = NOW + timedelta(hours=1.5)
    recs = []
    for i, p in enumerate([0.95, 0.5, 0.7, 0.2]):
        for r in pair(tip, p30=p):
            recs.append({**r, "event_id": f"e{i}:p{i}"})
    rep, _ = run(tmp_path, recs, max_items=2)
    assert [f["probability"]["value"] for f in rep["forecasts"]] == [0.5, 0.7]


def test_disagreement_flagged_and_paused_reported(tmp_path):
    led, exp, aud = make(tmp_path, pair(NOW + timedelta(hours=1.5), p30=0.5, p21=0.8))
    (exp / "ops.json").write_text(json.dumps({"labs": {"basketball": {"paused": "ESPN paused"}}}))
    rep = D.build_report(led, exp, aud, NOW)
    assert rep["forecasts"][0]["model_agreement"]["status"] == "disagree"
    assert rep["data_status"]["source_paused"] == "ESPN paused" and any("paused" in r for r in rep["status_reasons"])


def test_broken_chain_voids_report(tmp_path):
    led, exp, aud = make(tmp_path, pair(NOW + timedelta(hours=1.5)))
    p = led / "forecasts.jsonl"; p.write_text(p.read_text().replace("Test Player", "Edited Player", 1))
    rep = D.build_report(led, exp, aud, NOW)
    assert rep["status"] == "insufficient_evidence" and not rep["data_status"]["ledger_chain_ok"]


def test_empty_ledger(tmp_path):
    rep, _ = run(tmp_path, [])
    assert rep["status"] == "insufficient_evidence" and any("no NBA forecasts" in r for r in rep["status_reasons"])
