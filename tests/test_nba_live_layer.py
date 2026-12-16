"""NBA live layer, balldontlie client, reconciliation. No network: the HTTP session is mocked, files are tmp_path fixtures."""
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from labs.basketball.phase4 import live as LV, reconcile_live as RL
from labs.basketball.phase4.sources import balldontlie as B


# ---------------------------------------------------------------- fixtures
def _game(gid, tip, home, away, done):
    return {"game_id": gid, "tip": pd.Timestamp(tip, tz="UTC"), "date_et": (pd.Timestamp(tip, tz="UTC") - pd.Timedelta(hours=5)).strftime("%Y-%m-%d"),
            "home_abbreviation": home, "away_abbreviation": away, "home_display_name": {"BOS": "Boston Celtics", "WSH": "Washington Wizards", "GS": "Golden State Warriors", "SA": "San Antonio Spurs", "LAL": "Los Angeles Lakers"}[home],
            "away_display_name": {"BOS": "Boston Celtics", "WSH": "Washington Wizards", "GS": "Golden State Warriors", "SA": "San Antonio Spurs", "LAL": "Los Angeles Lakers"}[away],
            "completed": done, "home_id": 1, "away_id": 2, "status_type_name": "STATUS_SCHEDULED"}


@pytest.fixture
def frame():
    return pd.DataFrame([_game(1, "2026-12-15 03:00", "LAL", "SA", True), _game(2, "2026-12-16 01:00", "SA", "BOS", False),
                         _game(3, "2026-12-17 00:00", "BOS", "WSH", False), _game(4, "2026-12-17 00:30", "GS", "LAL", False)])


def _lineup_file(root, day, stamp, games):
    d = root / day
    d.mkdir(parents=True, exist_ok=True)
    (d / f"lineups_{day}_{stamp}.json").write_text(json.dumps({"games": games}))


def _lg(gid, status, text, home, away, lineup="Expected"):
    pl = lambda i: [{"personId": i, "playerName": f"P{i}", "lineupStatus": lineup, "position": "PG", "rosterStatus": "Active"}]
    return {"gameId": gid, "gameStatus": status, "gameStatusText": text, "homeTeam": {"teamAbbreviation": home, "players": pl(1)},
            "awayTeam": {"teamAbbreviation": away, "players": pl(2)}}


# ---------------------------------------------------------------- live layer
def test_tip_parse_et_to_utc():
    assert LV._tip_utc("20261216", "7:00 pm ET") == pd.Timestamp("2026-12-17 00:00", tz="UTC")
    assert LV._tip_utc("20261216", "11:00 pm ET") == pd.Timestamp("2026-12-17 04:00", tz="UTC")
    assert LV._tip_utc("20261216", "12:30 pm ET") == pd.Timestamp("2026-12-16 17:30", tz="UTC")
    assert LV._tip_utc("20261216", "Final") is None


def test_staleness_statement_and_missing(frame):
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    st = LV.staleness(frame, now)
    assert st["results_through_utc"].startswith("2026-12-15T03:00")
    assert st["missing_result_games"] == 1 and st["stale_team_game_counts"] == {"SA": 1, "BOS": 1}
    txt = LV.staleness_text(st)
    assert "completed results in the model frame run through 2026-12-15; features for games after that date are stale" in txt


def test_tsdb_coverage_counts_partial(frame):
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    ts = pd.DataFrame([{"source": "t", "event_id": "1", "start_utc": pd.Timestamp("2026-12-16 01:00", tz="UTC"), "home": "spurs", "away": "celtics",
                        "home_name": "", "away_name": "", "completed": True, "home_score": 100, "away_score": 99, "status": "FT"}])
    st = LV.staleness(frame, now, ts)
    assert st["tsdb_final_scores_available"] == 1 and st["tsdb_coverage"] == 1.0
    assert RL.scores_from_tsdb(["nba-2", "nba-3"], frame, ts)[0][:2] == ("nba-2", {"home_score": 100, "away_score": 99, "partial_source": "thesportsdb"})
    assert len(RL.scores_from_tsdb(["nba-2", "nba-3"], frame, ts)) == 1       # uncovered game stays pending


def test_schedule_check_and_tip_mismatch(frame, tmp_path):
    _lineup_file(tmp_path, "20261216", "20261216T160000Z", [_lg("0022600368", 1, "7:00 pm ET", "BOS", "WAS"), _lg("0022600999", 1, "8:00 pm ET", "NYK", "MIA")])
    # first snapshot of a later day for a game the schedule lists at a different time
    _lineup_file(tmp_path, "20261216", "20261216T170000Z", [_lg("0022600368", 1, "7:30 pm ET", "BOS", "WAS"), _lg("0022600999", 1, "8:00 pm ET", "NYK", "MIA")])
    # NB: schedule_check uses (ET date, home, away); game 3 is Dec 16 ET (tip 00:00Z Dec 17)
    lu = LV.lineup_games(tmp_path)
    assert len(lu) == 2 and lu.snapshot_utc.nunique() == 1     # latest snapshot per day only
    chk = LV.schedule_check(frame, lu)
    assert chk["matched_to_schedule"] == 1 and chk["nba_to_espn_game_id"] == {"0022600368": 3}
    assert chk["lineup_only"] == ["20261216 MIA@NYK"]
    assert len(chk["tip_mismatch"]) == 1 and chk["tip_mismatch"][0]["minutes"] == 30


def test_annotate_adds_statement_to_every_record(frame):
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    rep = LV.freshness_report(frame, now, {"official_pdf_utc": "x"}, lu=pd.DataFrame(columns=["day", "snapshot_utc"]))
    recs = [{"event_id": "nba-2", "limitations": ["a"], "data_completeness": "d", "factors": {"k": 1}},
            {"event_id": "nba-2:p77", "limitations": [], "data_completeness": "d", "factors": {}}]
    out = LV.annotate(recs, frame, rep)
    for r in out:
        assert any("features for games after that date are stale" in x for x in r["limitations"])
        assert "run through 2026-12-15" in r["data_completeness"]
        assert r["factors"]["data_staleness"]["home_results_missing"] == 1
    assert recs[0]["limitations"] == ["a"]       # inputs not mutated


def test_ledger_write_functions_never_called():
    import ast
    import labs.basketball.phase4.live as m, labs.basketball.prospective_live as pl, labs.basketball.phase4.reconcile_live as rl
    for mod in (m, pl, rl):
        names = {n.attr for n in ast.walk(ast.parse(open(mod.__file__).read())) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(ast.parse(open(mod.__file__).read())) if isinstance(n, ast.Name)}
        assert not names & {"record", "record_many", "record_outcome", "record_outcomes", "anchor"}, mod.__name__


def test_policy_refuses_espn_hosts():
    from apex.data import check_policy, SourcePaused
    with pytest.raises(SourcePaused):
        check_policy("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard")


def test_participation_labels_one_sided(tmp_path):
    g = _lg("0022600355", 3, "Final", "BOS", "WAS", "Confirmed")
    g["homeTeam"]["players"].append({"personId": 9, "playerName": "Out Guy", "lineupStatus": "Confirmed", "position": "", "rosterStatus": "Inactive"})
    g["homeTeam"]["players"].append({"personId": 8, "playerName": "Bench", "lineupStatus": "Confirmed", "position": "", "rosterStatus": "Active"})
    _lineup_file(tmp_path, "20261214", "20261215T031236Z", [g])
    d = RL.participation_labels(tmp_path).set_index("player").label.to_dict()
    assert d == {"P1": "starter_probably_played", "P2": "starter_probably_played", "Out Guy": "did_not_play", "Bench": "unknown"}


# ---------------------------------------------------------------- balldontlie (mocked)
class FakeResp:
    def __init__(self, body, code=200, headers=None):
        self._b, self.status_code, self.headers = body, code, headers or {}
        self.content = json.dumps(body).encode()

    def json(self):
        return self._b


class FakeSession:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.requests.append((url, params, dict(headers or {})))
        return self.responses.pop(0)


def _client(resp, env, **kw):
    sleeps, t = [], [0.0]
    c = B.Client(session=FakeSession(resp), env=env, sleep=lambda s: (sleeps.append(s), t.__setitem__(0, t[0] + s)), clock=lambda: t[0], store=False, **kw)
    return c, sleeps


def test_no_key_no_call():
    c, _ = _client([], {})
    with pytest.raises(B.NoApiKey):
        c.games(dates=["2026-12-16"])
    assert c._session.requests == [] and c.calls == 0


def test_key_only_in_header_never_in_repr_or_error(capsys):
    key = "SECRET-KEY-123"
    c, _ = _client([FakeResp({}, 401)], {B.ENV_KEY: key})
    assert key not in repr(c)
    with pytest.raises(RuntimeError) as e:
        c.teams()
    assert key not in str(e.value)
    assert c._session.requests[0][2]["Authorization"] == key and key not in c._session.requests[0][0]
    assert key not in capsys.readouterr().out + capsys.readouterr().err


def test_rate_limit_pagination_and_429_backoff():
    page1 = {"data": [{"id": 1}], "meta": {"next_cursor": 5}}
    page2 = {"data": [{"id": 2}], "meta": {}}
    c, sleeps = _client([FakeResp(page1), FakeResp({}, 429, {"Retry-After": "7"}), FakeResp(page2)], {B.ENV_KEY: "k"})
    rows = c.games(dates=["2026-12-16"])
    assert [r["id"] for r in rows] == [1, 2]
    assert c._session.requests[1][1]["cursor"] == 5
    assert 7.0 in sleeps                                       # honoured Retry-After
    assert sum(1 for s in sleeps if s >= B.MIN_INTERVAL_S - 1e-9 or s == 7.0) >= 2   # >= 12.5 s spacing between calls (5/min)


def test_stats_endpoint_behind_flag():
    c, _ = _client([], {B.ENV_KEY: "k"})
    with pytest.raises(B.StatsDisabled):
        c.stats(dates=["2026-12-16"])
    assert c._session.requests == []
    c2, _ = _client([FakeResp({"data": [{"min": "32:15", "pts": 20, "reb": 5, "ast": 4, "fg3a": 6, "fg3m": 2, "player": {"id": 1, "first_name": "A", "last_name": "B"},
                                          "team": {"abbreviation": "BOS"}, "game": {"id": 9, "date": "2026-12-16"}}], "meta": {}})],
                    {B.ENV_KEY: "k", B.ENV_STATS: "1"})
    rows = B.player_rows(c2.stats(dates=["2026-12-16"]))
    assert rows[0]["minutes"] == pytest.approx(32.25) and rows[0]["name"] == "A B" and rows[0]["team_abbr"] == "BOS"


def test_final_scores_parser_and_reconcile(frame):
    games = [{"date": "2026-12-15", "status": "Final", "home_team": {"abbreviation": "SAS"}, "visitor_team": {"abbreviation": "BOS"},
              "home_team_score": 101, "visitor_team_score": 99},
             {"date": "2026-12-17", "status": "7:00 pm ET", "home_team": {"abbreviation": "BOS"}, "visitor_team": {"abbreviation": "WAS"},
              "home_team_score": 0, "visitor_team_score": 0}]
    assert B.final_scores(games) == [("2026-12-15", "SAS", "BOS", 101, 99)]
    out = RL.scores_from_balldontlie(["nba-2", "nba-3"], frame, games)
    assert [o[0] for o in out] == ["nba-2"] and out[0][1] == {"home_score": 101, "away_score": 99}
    assert B.minutes("") == 0.0 and B.minutes(None) == 0.0


def test_env_var_name_is_the_only_key_source():
    src = open(B.__file__).read()
    assert src.count("BALLDONTLIE_API_KEY") >= 1 and "api_key=" not in src and "print(" not in src
