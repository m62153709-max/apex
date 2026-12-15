"""Regression tests for the tennis prospective plugin defects found by the Phase II audit."""
import json
from datetime import datetime, timezone

from labs.tennis import prospective as TP


def test_audit_status_read_from_files(tmp_path, monkeypatch):
    (tmp_path / "TEN-E11.json").write_text('{"status": "Rejected"}')
    (tmp_path / "TEN-E13.json").write_text('{"status": "Replicated"}')
    monkeypatch.setattr(TP, "AUDITS", tmp_path)
    assert TP.audit_status("TEN-E11") == "Rejected" and TP.audit_status("TEN-E15") == "no audit record"
    lim = " ".join(TP.component_limitations("atp"))
    assert "TEN-E11 audit status: Rejected" in lim and "TEN-E13 audit status: Replicated" in lim
    assert "TEN-E15 audit status: no audit record" in lim and "not published" in lim and "unaudited" not in lim


def test_limitations_follow_real_audit_files():
    lim = " ".join(TP.component_limitations("wta"))
    for eid in ("TEN-E12", "TEN-E14", "TEN-E16"):
        assert f"{eid} audit status: {TP.audit_status(eid)}" in lim


def comp(cid, a, b, la, lb, name="STATUS_FINAL", completed=True, winner=None):
    wa = sum(x > y for x, y in zip(la, lb)) > sum(y > x for x, y in zip(la, lb)) if winner is None else winner
    return {"id": cid, "status": {"type": {"completed": completed, "name": name}},
            "competitors": [{"athlete": {"displayName": a}, "winner": wa, "linescores": [{"value": v} for v in la]},
                            {"athlete": {"displayName": b}, "winner": not wa, "linescores": [{"value": v} for v in lb]}]}


def rec(cid, a, b, start="2027-01-05T03:00:00+00:00", bo=3, tour="ATP"):
    return {"event_id": f"tennis-{cid}", "event_start": start, "description": f"{tour} Open R32: {a} vs {b}",
            "assumptions": ["Hard surface (history)", f"best of {bo}; match is completed"],
            "factors": {"player_a": a, "player_b": b}}


def run(monkeypatch, tmp_path, comps, pending, now=datetime(2027, 1, 6, tzinfo=timezone.utc)):
    page = tmp_path / "page.json"
    page.write_text(json.dumps({"events": [{"groupings": [{"competitions": comps}]}]}))
    calls = []
    monkeypatch.setattr(TP, "fetch", lambda url, *a, **k: calls.append(url) or page)
    return TP.outcomes(pending, now), calls


def test_outcomes_resolve_and_skip(monkeypatch, tmp_path):
    comps = [comp("1", "Ann Z", "Bob Y", [6, 3, 7], [4, 6, 5]),          # A wins in three, deciding set
             comp("2", "Cy X", "Dan W", [6, 6], [7, 3]) | {},              # B... see below
             comp("3", "Eve V", "Flo U", [6, 2], [3, 1], name="STATUS_IN_PROGRESS", completed=False),
             comp("4", "Gus T", "Hal S", [6, 3], [4, 2], name="STATUS_RETIRED"),
             comp("5", "Ivy R", "Jon Q", [6, 2], [3, 3])]                  # retirement: only one set, best of 3
    comps[1] = comp("2", "Cy X", "Dan W", [4, 3], [6, 6])
    pend = [rec(1, "Ann Z", "Bob Y"), rec(2, "Cy X", "Dan W"), rec(3, "Eve V", "Flo U"), rec(4, "Gus T", "Hal S"),
            rec(5, "Ivy R", "Jon Q"), rec(6, "Kim P", "Lou O"), {**rec(7, "A", "B"), "event_start": "2027-01-07T00:00:00+00:00"}]
    res, calls = run(monkeypatch, tmp_path, comps, pend)
    got = {e: o for e, o, _ in res}
    assert set(got) == {"tennis-1", "tennis-2"}                           # unfinished/unknown/not-started: nothing
    assert got["tennis-1"] == {"home_score": 2, "away_score": 1, "games": 31, "home_won": True, "winner": "Ann Z",
                               "deciding_set": True}
    assert got["tennis-2"]["winner"] == "Dan W" and got["tennis-2"]["deciding_set"] is False
    assert got["tennis-2"]["games"] == 19 and len(calls) == 1             # one request for the window


def test_best_of_five_requires_three_sets():
    f = rec(1, "A B", "C D", bo=5)
    c = comp("1", "A B", "C D", [6, 6], [3, 4])                            # two sets only in best of five: retirement
    assert TP._result(c, f) is None
    c = comp("1", "A B", "C D", [6, 6, 6], [3, 4, 4])
    assert TP._result(c, f)["deciding_set"] is False


def test_future_only_makes_no_request(monkeypatch, tmp_path):
    res, calls = run(monkeypatch, tmp_path, [], [{**rec(1, "A", "B"), "event_start": "2027-02-01T00:00:00+00:00"}])
    assert res == [] and calls == []
