import numpy as np, pytest
from apex import metrics as M, ledger

def test_proper_scores():
    y = np.array([1, 0, 1, 0.]); p = np.array([.9, .1, .8, .3])
    assert M.brier(y, p) == pytest.approx((.01 + .01 + .04 + .09) / 4)
    assert M.log_loss(y, p) < M.log_loss(y, np.full(4, .5))

def test_crps_matches_monte_carlo():
    rng = np.random.default_rng(0); x = rng.normal(1, 2, 400000); y = 2.5
    mc = np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x - rng.permutation(x)))
    assert M.crps_gaussian_each(y, 1, 2) == pytest.approx(mc, rel=0.01)

def test_bootstrap_detects_effect():
    rng = np.random.default_rng(0)
    r = M.paired_bootstrap(rng.normal(-0.1, 0.2, 2000), np.arange(2000) // 10)
    assert r["ci95"][1] < 0

def _fc(start):
    return {k: "x" for k in ledger.REQUIRED} | {"event_start": start, "information_cutoff": "2000-01-01T00:00:00+00:00"}

def test_ledger_rejects_past_and_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "FORECASTS", tmp_path / "f.jsonl")
    with pytest.raises(AssertionError):
        ledger.record(_fc("2001-01-01T00:00:00+00:00"))
    ledger.record(_fc("2999-01-01T00:00:00+00:00"))
    assert ledger.verify(tmp_path / "f.jsonl") == 1
    f = tmp_path / "f.jsonl"; f.write_text(f.read_text().replace('"sport": "x"', '"sport": "y"'))
    with pytest.raises(AssertionError):
        ledger.verify(f)

def test_ledger_caller_cannot_backdate(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "FORECASTS", tmp_path / "f.jsonl")
    r = ledger.record(_fc("2999-01-01T00:00:00+00:00") | {"generated_at": "1990-01-01T00:00:00+00:00", "seq": 99})
    assert r["generated_at"] > "2026" and r["seq"] == 0

def test_ledger_batch_horizons_and_truncation(tmp_path, monkeypatch):
    f = tmp_path / "f.jsonl"
    monkeypatch.setattr(ledger, "FORECASTS", f)
    a = _fc("2999-01-01T00:00:00+00:00")
    past = _fc("2001-01-01T00:00:00+00:00")
    _, n, refused = ledger.record_many([a, a | {"horizon": "T-2h"}, a, past])
    assert (n, refused) == (2, 1)
    ledger.anchor()
    f.write_text(f.read_text().splitlines()[0] + "\n")
    with pytest.raises(AssertionError):
        ledger.verify(f)

def test_pmf_crps_and_coverage():
    pmf = np.tile(np.array([0.25, 0.5, 0.25]), (2, 1))
    crps, logs, mean, cover = M.pmf_scores(np.array([1, 2]), pmf)
    assert crps[0] == pytest.approx(0.125) and crps[1] == pytest.approx(0.625) and mean[0] == 1
    assert cover[95].all()

def test_fetch_adopts_unrecorded_cache_and_protect_blocks_writes(tmp_path, monkeypatch):
    import os, stat
    from apex import data
    monkeypatch.setattr(data, "RAW", tmp_path / "raw")
    monkeypatch.setattr(data, "MANIFESTS", tmp_path / "man")
    monkeypatch.setattr(data, "ROOT", tmp_path)
    p = tmp_path / "raw" / "x" / "a.csv"
    p.parent.mkdir(parents=True)
    p.write_text("1")
    data.fetch("http://invalid.example/a", "a.csv", "x", "s", "l")
    assert "adopted" in (tmp_path / "man" / "x.jsonl").read_text()
    if hasattr(stat, "UF_IMMUTABLE") and hasattr(os, "chflags"):
        data.protect(p)
        with pytest.raises(PermissionError):
            p.write_text("2")
        os.chflags(p, 0)  # this test's own temporary files
        os.chflags(tmp_path / "man" / "x.jsonl", 0)


def test_quantile_crps_weights_unequal_levels():
    import numpy as np
    from apex.metrics import quantile_crps_each
    y = np.array([1.0, 3.0])
    eq = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    q = np.tile(np.array([-1.0, 0.0, 1.0, 2.0, 3.0]), (2, 1))
    # equal spacing: matches twice the plain mean pinball loss
    d = y[:, None] - q
    plain = 2 * np.mean(np.maximum(eq * d, (eq - 1) * d), axis=1)
    assert np.allclose(quantile_crps_each(y, q, eq), plain)
    # a cluster of extra levels near the median must not dominate the score
    lv = np.array([0.05, 0.45, 0.5, 0.55, 0.95])
    qq = np.tile(np.array([-2.0, 0.5, 1.0, 1.5, 4.0]), (2, 1))
    w = np.array([0.25, 0.225, 0.05, 0.225, 0.25])
    dd = y[:, None] - qq
    assert np.allclose(quantile_crps_each(y, qq, lv), 2 * np.sum(w * np.maximum(lv * dd, (lv - 1) * dd), axis=1))
