"""Regression tests: audit status is read at forecast time (not hard-coded); research injury snapshots are pinned."""
import json
from pathlib import Path

from apex import ROOT
from labs.basketball.phase2 import audit, data as D

LAB = ROOT / "labs" / "basketball"


def test_audit_status_read_from_file(tmp_path, monkeypatch):
    (tmp_path / "research" / "audits").mkdir(parents=True)
    (tmp_path / "research" / "audits" / "BB-E99.json").write_text(json.dumps({"id": "BB-E99", "status": "Inconclusive"}))
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    assert audit.status("BB-E99") == "Inconclusive"
    assert audit.status("BB-E98") == audit.NONE == "no audit record"
    (tmp_path / "research" / "audits" / "BB-E99.json").write_text(json.dumps({"id": "BB-E99", "status": "Replicated"}))
    assert audit.text(["BB-E99"]) == "BB-E99 Replicated"      # follows the file, no cache or constant


def test_real_audit_records_are_used():
    assert audit.status("BB-E10") == json.loads((ROOT / "research/audits/BB-E10.json").read_text())["status"]


def test_no_hardcoded_unaudited_in_plugin_sources():
    for f in ("phase2/forecast_players_v21.py", "phase2/forecast_games.py", "prospective.py"):
        assert "unaudited" not in (LAB / f).read_text().lower(), f


def test_injury_snapshot_pinned_for_research(tmp_path):
    for n in ("20261214T0500Z", "20261215T0508Z"):
        (tmp_path / f"injury_report_2027__{n}.parquet").write_text("")
    pinned = D.injury_snapshot(tmp_path, D.RESEARCH_SNAPSHOT)
    assert pinned.name == D.RESEARCH_SNAPSHOT                   # a newer file arriving does not change research input
    (tmp_path / "injury_report_2027__20261216T0000Z.parquet").write_text("")
    assert D.injury_snapshot(tmp_path, D.RESEARCH_SNAPSHOT).name == D.RESEARCH_SNAPSHOT
    assert D.injury_snapshot(tmp_path, None).name == "injury_report_2027__20261216T0000Z.parquet"


def test_snapshot_time_and_default_is_pinned():
    p = Path("injury_report_2027__20261215T0508Z.parquet")
    assert D.snapshot_time(p) == "2026-12-15T05:08:00+00:00"
    assert D.snapshot_time(Path("injury_report_2027.parquet")) is None
    assert D.injuries.__defaults__[-1] == D.RESEARCH_SNAPSHOT   # default (research) call is pinned
    snap = ROOT / "data/raw/nba/nba_stats_injury_report" / D.RESEARCH_SNAPSHOT
    if not snap.exists() and not (ROOT / "data/raw/nba").exists():
        import pytest
        pytest.skip("raw NBA injury snapshots are not distributed; fetch with labs.basketball.refresh (see DATA_SOURCES.md)")
    assert snap.exists()
