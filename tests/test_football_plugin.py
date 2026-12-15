"""Regression tests for the football prospective plugin defects found by the Phase II audit."""
import numpy as np

from labs.football.phase2 import forecast_players as FP


def test_counts_clipped_at_zero_and_monotone():
    q = np.array([-0.06, -0.01, 0.4, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    for stat in ("carries", "targets", "rec", "pass_att", "snaps"):
        out = FP.clip_quantiles(stat, q)
        assert out.min() >= 0 and (np.diff(out) >= 0).all()
    assert FP.clip_quantiles("snaps", np.array([50.0, 140.0]))[-1] == 100
    assert FP.clip_quantiles("rush_yds", np.array([-5.0, 3.0]))[0] == -5.0     # yardage may be negative
    out = FP.clip_quantiles("carries", np.array([[-1.0, 2.0], [3.0, 1.0]]))     # also row-wise and non-monotone input
    assert (np.diff(out, axis=1) >= 0).all() and out.min() >= 0


def test_report_model_gated_to_final_reports():
    assert not FP.use_report_model(True, 120.0)     # mid-week partial report, Monday-Wednesday
    assert not FP.use_report_model(True, FP.FINAL_REPORT_HOURS + 0.1)
    assert FP.use_report_model(True, FP.FINAL_REPORT_HOURS)
    assert FP.use_report_model(True, 20.0)
    assert not FP.use_report_model(False, 10.0)     # no report rows: no-report model regardless


def test_audit_status_read_from_audits_not_metadata(tmp_path, monkeypatch):
    (tmp_path / "X-E1.json").write_text('{"status": "Replicated"}')
    monkeypatch.setattr(FP, "AUDITS", tmp_path)
    assert FP.audit_status("X-E1") == "Replicated"
    assert FP.audit_status("X-E2") == "no audit record"
