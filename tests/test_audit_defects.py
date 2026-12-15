"""Regression tests for defects found by the independent audit of commit f596dba (2026-12-14).

All have been fixed; they now run as ordinary regression tests. Everything runs on temporary files; the real ledger and raw data are never touched and no
file flags are set.
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from apex import ROOT, data, experiment, integrity, ledger, metrics as M, scoring

FUTURE = "2999-01-01T00:00:00+00:00"


def defect(reason):
    """All fixed 2026-12-14; kept as regression tests. `reason` records the original defect."""
    return lambda f: f


def _fc(event_id="e1", **kw):
    return ({k: "x" for k in ledger.REQUIRED}
            | {"event_id": event_id, "event_start": FUTURE, "information_cutoff": "2000-01-01T00:00:00+00:00"} | kw)


@pytest.fixture
def tmp_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "FORECASTS", tmp_path / "forecasts.jsonl")
    monkeypatch.setattr(ledger, "OUTCOMES", tmp_path / "outcomes.jsonl")
    return tmp_path


@defect("ledger guards are assert statements: `python -O` records forecasts for events already started")
def test_ledger_guards_survive_optimised_mode(tmp_path):
    code = ("import sys, pathlib\nfrom apex import ledger\n"
            "ledger.FORECASTS = pathlib.Path(sys.argv[1])\n"
            "f = {k: 'x' for k in ledger.REQUIRED}\n"
            "f.update(event_start='2001-01-01T00:00:00+00:00', information_cutoff='2000-01-01T00:00:00+00:00')\n"
            "try:\n    ledger.record(f)\nexcept Exception:\n    sys.exit(0)\nsys.exit(1)\n")
    r = subprocess.run([sys.executable, "-O", "-c", code, str(tmp_path / "f.jsonl")], cwd=ROOT)
    assert r.returncode == 0


@defect("record_many: one unparseable timestamp raises and drops the whole batch instead of refusing that item")
def test_record_many_refuses_only_the_bad_item(tmp_ledger):
    _, n, refused = ledger.record_many([_fc("good"), _fc("bad", event_start="TBD")])
    assert (n, refused) == (1, 1)


@defect("record_outcomes accepts a result for an event that has not started; the first record then stands for ever")
def test_outcome_cannot_precede_event(tmp_ledger):
    ledger.record(_fc())
    try:
        n = ledger.record_outcome("e1", {"home_score": 1, "away_score": 0}, "test")
    except (AssertionError, ValueError):
        return
    assert n == 0


@defect("verify(OUTCOMES) checks the outcomes chain against the forecast anchors and reports tampering")
def test_verify_outcomes_after_anchor(tmp_ledger):
    ledger.record(_fc())
    ledger.anchor()
    assert ledger.verify(ledger.FORECASTS) == 1
    assert ledger.verify(ledger.OUTCOMES) == 0


@defect("score(): a baseline without sigma is scored by MAE while the primary with sigma is scored by CRPS")
def test_never_compare_mae_with_crps(monkeypatch):
    n = 40
    y = np.random.default_rng(0).normal(0, 5, n)
    df = pd.DataFrame({"event_id": [str(i) for i in range(n)], "event_time": pd.date_range("2025-01-01", periods=n),
                       "season": 2025, "split": "test", "y": y, "mu__base": 0.0, "mu__prim": 0.0, "sigma__prim": 5.0})
    meta = {"task": "continuous", "baseline": "base", "primary": "prim"}
    monkeypatch.setattr(experiment, "load", lambda i: (meta, df))
    cmp = scoring.score("X")["splits"]["test"]["vs_baseline"].get("prim")
    # identical means: the only fair comparisons are no comparison at all, or a zero difference
    assert cmp is None or abs(cmp["mean"]) < 1e-9


@defect("pmf_scores: a negative outcome silently indexes from the top of the support")
def test_pmf_scores_rejects_negative_outcome():
    pmf = np.array([[0.7, 0.2, 0.1]])
    with pytest.raises((AssertionError, ValueError)):
        M.pmf_scores(np.array([-1]), pmf)


@defect("pmf_scores clips the outcome to each model's own support, so a shorter pmf is rewarded on tail outcomes")
def test_pmf_scores_comparable_across_support_lengths():
    short = np.array([[0.1, 0.1, 0.8]])               # "2 or more" = 0.8
    long = np.zeros((1, 12)); long[0, [0, 1, 10]] = [0.1, 0.1, 0.8]
    crps_short, crps_long = (M.pmf_scores(np.array([10]), p)[0][0] for p in (short, long))
    # the long model puts 0.8 exactly on the outcome; it must not score worse than the lumped one
    assert crps_long <= crps_short + 1e-12


def _data_dirs(tmp_path, monkeypatch, module):
    monkeypatch.setattr(module, "RAW", tmp_path / "raw")
    monkeypatch.setattr(module, "MANIFESTS", tmp_path / "man")
    monkeypatch.setattr(module, "ROOT", tmp_path)


@defect("fetch adopts an unrecorded cached file but never makes it immutable")
def test_adopted_cache_is_protected(tmp_path, monkeypatch):
    _data_dirs(tmp_path, monkeypatch, data)
    seen = []
    monkeypatch.setattr(data, "protect", lambda p, append_only=False: seen.append((p.name, append_only)))
    f = tmp_path / "raw" / "x" / "a.csv"
    f.parent.mkdir(parents=True)
    f.write_text("1")
    data.fetch("http://invalid.example/a", "a.csv", "x", "s", "l")
    assert ("a.csv", False) in seen


@defect("fetch stores and freezes an empty response; the next call must rename over an immutable file and fails")
def test_empty_download_is_not_frozen(tmp_path, monkeypatch):
    _data_dirs(tmp_path, monkeypatch, data)
    frozen = []
    monkeypatch.setattr(data, "protect", lambda p, append_only=False: None if append_only else frozen.append(p.name))

    class Empty:
        content = b""
        def raise_for_status(self): pass

    monkeypatch.setattr(data.requests, "get", lambda *a, **k: Empty())
    try:
        data.fetch("http://invalid.example/e", "e.csv", "x", "s", "l", pause=0)
    except Exception:
        pass
    assert frozen == []


@defect("integrity.verify lets a later manifest line re-baseline a modified file and ignores pinned versions")
def test_integrity_detects_rebaselined_file(tmp_path, monkeypatch):
    import hashlib
    _data_dirs(tmp_path, monkeypatch, integrity)
    f = tmp_path / "raw" / "x" / "a.csv"
    f.parent.mkdir(parents=True)
    (tmp_path / "man" / "versions").mkdir(parents=True)
    old, new = (hashlib.sha256(s).hexdigest() for s in (b"1", b"2"))
    f.write_bytes(b"2")
    (tmp_path / "man" / "x.jsonl").write_text("".join(
        json.dumps({"path": "raw/x/a.csv", "sha256": h}) + "\n" for h in (old, new)))
    (tmp_path / "man" / "versions" / "v1.json").write_text(json.dumps({"raw/x/a.csv": old}))
    assert integrity.verify()["changed"] == ["raw/x/a.csv"]
