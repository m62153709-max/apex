"""Independent-event accounting, freezing and scheduler health (Phase III validation workstream)."""
import importlib.util, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from apex import freeze, prospective_models as PM, ROOT

def _fc(eid, mv, dist, kind="game", start="2026-12-20T00:30:00+00:00", hz="T-6h", seq=0):
    return {"event_id": eid, "sport": "nba", "model_version": mv, "distribution": dist, "kind": kind,
            "event_start": start, "horizon": hz, "seq": seq}

def test_records_vs_independent_events_and_clusters():
    rng = np.random.default_rng(1)
    fcs, outs = [], []
    for g in range(30):
        gid = f"nba-{g}"
        start = f"2026-12-{10 + g % 10:02d}T00:30:00+00:00"
        for p in range(8):
            q = {k: v for k, v in zip(PM.QK, [2, 4, 6, 8, 10, 12, 14])}
            fcs.append(_fc(f"{gid}:p{p}", "m", {"p_play": 0.9, "pts": {"mean": 8, **q}}, "player", start))
            outs.append({"event_id": f"{gid}:p{p}", "outcome": {"played": True, "pts": float(rng.integers(0, 17))}})
    models = PM.build_models(fcs, outs)
    t = models["m"]["targets"]["stat:pts"]
    assert t["n_records"] == 240 and t["n_games"] == 30 and t["n_dates"] == 10
    assert t["design_effect_records_per_game"] == 8
    lo, hi = t["metric"]["ci95_game"]
    assert lo < t["metric"]["value"] < hi
    assert sum(t["calibration"]["pit_hist"]) == 240
    assert 0 <= t["calibration"]["coverage80"] <= 1
    assert models["m"]["targets"]["p_play"]["n_games"] == 30

def test_game_targets_and_horizon_split():
    fcs = [_fc(f"g{i}", "v", {"p_home": 0.6, "margin_mean": 3, "margin_sd": 12, "total_mean": 220, "total_sd": 18},
               hz="T-6h" if i % 2 else "T-24h") for i in range(20)]
    outs = [{"event_id": f"g{i}", "outcome": {"home_score": 100 + i, "away_score": 95}} for i in range(20)]
    m = PM.build_models(fcs, outs)["v"]["targets"]
    assert set(m) == {"win", "margin", "total"}
    assert set(m["win"]["by_horizon"]) == {"T-6h", "T-24h"}
    assert m["win"]["calibration"]["bins"] and "pit_hist" in m["margin"]["calibration"]

def test_cluster_boot_wider_than_naive_with_correlation():
    vals = np.repeat(np.random.default_rng(0).normal(size=20), 10)  # perfectly correlated within cluster
    cl = np.repeat(np.arange(20), 10)
    lo, hi = PM.cluster_boot(vals, cl)
    naive = 1.96 * vals.std() / np.sqrt(len(vals))
    assert (hi - lo) / 2 > naive * 2
    assert PM.cluster_boot([1.0, 2.0], ["a", "a"]) is None

def test_game_id_and_slate_date():
    assert PM.game_id("nba-401:p123") == "nba-401" and PM.game_id("nfl_2026_14") == "nfl_2026_14"
    assert PM.slate_date("2026-12-16T01:00:00Z") == "2026-12-15"

def test_freeze_is_deterministic(tmp_path):
    a = tmp_path / "a.py"; a.write_text("x=1")
    h1 = freeze.freeze(tmp_path, [a])["spec_hash"]
    assert h1 == freeze.freeze(tmp_path, [a])["spec_hash"]
    a.write_text("x=2")
    assert freeze.freeze(tmp_path, [a])["spec_hash"] != h1

def _health():
    spec = importlib.util.spec_from_file_location("health_t", ROOT / "ops" / "health.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def test_next_slot_and_log_parsing(tmp_path):
    h = _health()
    now = datetime(2026, 12, 15, 5, 0).astimezone()
    n = h.next_slot(now, [(7, 0), (11, 0)])
    assert (n.hour, n.minute) == (7, 0) and n > now
    late = datetime(2026, 12, 15, 23, 0).astimezone()
    assert h.next_slot(late, [(7, 0)]).day == 16
    assert h.log_info(tmp_path / "none.log")["exists"] is False
    log = tmp_path / "d.log"
    log.write_text('Traceback (most recent call last):\n{"basketball": {"new": 1, "errors": 0}}\n')
    info = h.log_info(log)
    assert info["last_cycle_summary"]["basketball"]["new"] == 1 and info["errors"]

def test_health_build_is_read_only_and_complete():
    h = _health().build()
    for k in ("scheduler", "last_successful_cycle", "plugins", "last_data_refresh", "next_expected_slot_local", "warnings", "errors"):
        assert k in h
    assert h["scheduler"]["slots_local"][0] == "07:00"
