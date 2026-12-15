"""No network, no spend: the Monid pilot cannot run without authorisation and cannot exceed its cap."""
import json
import pytest
from labs.intelligence.phase3 import pilot_monid as P

OK = {P.AUTH_VAR: P.AUTH_VAL, P.X_VAR: P.X_VAL}


class Fake:
    def __init__(self, fail_at=None, cost=None):
        self.calls, self.fail_at, self.cost = [], fail_at, cost

    def run(self, provider, endpoint, inp, max_cost_usd, save_path):
        self.calls.append((provider, endpoint, max_cost_usd))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("boom")
        return {"cost": self.cost, "items": []} if self.cost is not None else {"items": []}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "SPEND_FILE", tmp_path / "spend.json")
    monkeypatch.setattr(P, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(P.subprocess, "run", lambda *a, **k: pytest.fail("subprocess (network) used"))
    return tmp_path


def test_authorization_requires_all_three():
    assert P.authorized(OK, True)
    assert not P.authorized(OK, False)
    assert not P.authorized({}, True)
    assert not P.authorized({P.AUTH_VAR: P.AUTH_VAL}, True)  # X terms var missing
    assert not P.authorized({P.AUTH_VAR: "yes", P.X_VAR: P.X_VAL}, True)  # wrong value


def test_dry_run_and_partial_auth_never_call_client(sandbox):
    f = Fake()
    assert P.main([], env={}, client=f) == 0
    assert P.main(["--execute"], env={}, client=f) == 0
    assert P.main([], env=OK, client=f) == 0  # env but no flag
    assert f.calls == []


def test_missing_windows_refuses_even_if_authorized(sandbox):
    f = Fake()
    assert P.main(["--execute", "--windows", str(sandbox / "none.json")], env=OK, client=f) == 2
    assert f.calls == []


def test_every_call_has_max_cost_and_worst_case_under_cap():
    calls = P.build_calls(P.load_windows(None)[0])
    assert all(c["max_cost_usd"] > 0 for c in calls)
    assert P.worst_case(calls) <= P.CAP_USD


def test_cap_enforced_before_call(sandbox):
    led = P.Ledger(sandbox / "spend.json")
    calls = [{"provider": "p", "endpoint": "/e", "input": {}, "tag": f"t{i}", "max_cost_usd": 0.1} for i in range(5)]
    f = Fake()
    with pytest.raises(RuntimeError, match="cap"):
        P.execute(calls, f, led, raw_dir=sandbox / "raw", record=False)
    assert len(f.calls) == 2 and led.spent() <= P.CAP_USD  # third call (0.3) refused before being sent
    assert json.loads((sandbox / "spend.json").read_text())["spent_usd"] <= P.CAP_USD


def test_cap_persists_across_runs(sandbox):
    (sandbox / "spend.json").write_text(json.dumps({"spent_usd": 0.249, "calls": 1, "log": []}))
    led = P.Ledger(sandbox / "spend.json")
    f = Fake()
    with pytest.raises(RuntimeError):
        P.execute([{"provider": "p", "endpoint": "/e", "input": {}, "tag": "x", "max_cost_usd": 0.002}], f, led,
                  raw_dir=sandbox / "raw", record=False)
    assert f.calls == []


def test_stops_at_first_error(sandbox):
    led = P.Ledger(sandbox / "spend.json")
    calls = [{"provider": "p", "endpoint": "/e", "input": {}, "tag": f"t{i}", "max_cost_usd": 0.001} for i in range(10)]
    f = Fake(fail_at=3)
    with pytest.raises(RuntimeError, match="boom"):
        P.execute(calls, f, led, raw_dir=sandbox / "raw", record=False)
    assert len(f.calls) == 3


def test_settle_trues_down_but_never_below_zero_or_above_reserve(sandbox):
    led = P.Ledger(sandbox / "spend.json")
    led.reserve("a", 0.01); led.settle(0.01, 0.0004)
    assert led.spent() == pytest.approx(0.0004)
    led.reserve("b", 0.01); led.settle(0.01, 5.0)  # absurd report ignored: stays at reserve
    assert led.spent() == pytest.approx(0.0104)
