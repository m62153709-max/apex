import pytest
from apex import data


def test_paused_host_blocked_before_any_request(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network must not be touched for a paused host")
    monkeypatch.setattr(data.requests, "get", boom)
    with pytest.raises(data.SourcePaused):
        data.check_policy("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard")
    with pytest.raises(data.SourcePaused):
        data.check_policy("https://sports.core.api.espn.com/x")


def test_other_hosts_allowed():
    data.check_policy("https://api.open-meteo.com/v1/forecast")
    data.check_policy("https://github.com/nflverse/nflverse-data")
