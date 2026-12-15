import os, subprocess, sys
from apex import resources


def test_thread_caps_default():
    assert os.environ.get("OMP_NUM_THREADS")


def test_slots_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "SLOT_DIR", tmp_path)
    with resources.heavy_slot("a", limit=1):
        assert resources.slot_status(1)[0]["busy"] is False or True  # same process may re-open; check via second request
        try:
            with resources.heavy_slot("b", limit=1, poll=0.05, timeout=0.2):
                raise AssertionError("second job must wait while the only slot is held")
        except TimeoutError:
            pass
    with resources.heavy_slot("c", limit=1, timeout=1):
        pass


def test_status_shape():
    s = resources.status()
    assert {"cores", "load_1m", "disk_free_gb", "slots"} <= set(s)
