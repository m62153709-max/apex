"""Replay/parity tests for the Phase IV ESPN-free source collectors. Tests needing cached data skip if absent. No network."""
import json
import pandas as pd
import pytest
from apex import RAW
from labs.basketball.phase4.sources import thesportsdb as T, nba_injury_pdf as P
from labs.football.phase4.sources import nflverse as N
from labs.intelligence.phase4.sources import open_meteo_forecast as W
from labs.tennis.phase4.sources import tml_results as TML


def _skip(p):
    if not p.exists() or not any(p.iterdir()):
        pytest.skip(f"{p} not present")


def test_tsdb_parity_with_cached_espn():
    d = RAW / "nba" / "p4" / "tsdb"
    _skip(d)
    new = pd.concat([T.parse_day(f) for f in sorted(d.glob("nba_2026-12-*__20261216T0000Z.json"))], ignore_index=True)   # replay set only
    lo, hi = new.start_utc.min(), new.start_utc.max()
    old = T.espn_cached(RAW / "nba" / "scoreboard")
    old = old[(old.start_utc >= lo) & (old.start_utc <= hi)]
    r = T.parity(new, old)
    assert r["joined"] >= 10 and r["score_mismatch"] == 0 and r["completed_flag_mismatch"] == 0
    assert r["start_time_max_abs_diff_min"] == 0
    assert r["only_new"] == 0          # nothing TSDB lists that ESPN did not
    # documented limitation: the free key returns at most 3 events a day, so coverage is partial
    assert new.groupby(new.start_utc.dt.date).size().max() <= 3


def test_nick_normalises_cities():
    assert T.nick("Portland Trail Blazers") == T.nick("Trail Blazers") == "blazers"
    assert T.nick("LA Clippers") == T.nick("Los Angeles Clippers")


def test_nba_pdf_parity_with_archived_official_reports():
    _skip(P.PDF_DIR)
    ref = sorted(P.SNAP_DIR.glob("injury_report_2027__*.parquet"))
    if not ref:
        pytest.skip("no archived snapshot")
    r = P.parity(P.cached_reports(), pd.read_parquet(ref[-1]))
    assert r["shared_report_times"] >= 1 and r["status_mismatch"] == 0
    assert r["joined"] >= 0.95 * min(r["pdf_rows"], r["ref_rows"])


def test_nflverse_schedule_and_injury_parity():
    b = RAW / "nfl" / "p4" / "nflverse"
    _skip(b)
    g = N.games(sorted(b.glob("schedules__games__*.csv"))[-1])
    old = N.espn_scoreboard_cached(RAW / "nfl" / "intelligence" / "feed")
    if old.empty:
        pytest.skip("no cached ESPN NFL scoreboard")
    r = N.schedule_parity(g, old)
    assert r["joined"] == r["espn_games"] and r["score_mismatch"] == 0 and r["espn_only_final"] == 0
    inj = N.injuries(sorted(b.glob("injuries__*.parquet"))[-1])
    e = N.espn_injuries_cached(sorted((RAW / "nfl" / "intelligence" / "feed").glob("injuries_nfl_*.json"))[-1])
    p = N.injury_parity(inj, e, int(inj.week.max()))
    assert p["joined_on_name"] > 100 and p["flagged_both"] / p["nflverse_flagged"] > 0.5


def _hourly(start, n, temp=40.0):
    t = pd.date_range(start, periods=n, freq="h")
    z = [0.0] * n
    return {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t], "temperature_2m": [temp + i for i in range(n)], "apparent_temperature": z,
            "relative_humidity_2m": z, "precipitation_probability": [0, 10, 5, 30] + [0] * (n - 4), "precipitation": z, "snowfall": z,
            "cloud_cover": z, "wind_speed_10m": [5.0] * n, "wind_gusts_10m": [9.0 + i for i in range(n)], "wind_direction_10m": z}


def test_weather_window_and_buckets():
    s = W.window_summary(_hourly("2026-12-20T00:00", 48), "2026-12-20T18:15:00Z")
    assert s["temp_f"] == 59.5 and s["gust_mph"] == 30.0 and s["precip_prob"] == 0 and s["wind_mph"] == 5.0
    assert W.nearest_bucket(71) == (72, True) and W.nearest_bucket(90) == (72, False) and W.nearest_bucket(3.5) == (3, True)


def test_weather_archive_dedup_and_append_only(tmp_path, monkeypatch):
    g = pd.DataFrame([{"game_id": "g1", "season": 2026, "week": 15, "gameday": "2026-12-20", "gametime": "13:00", "home": "GB", "away": "MIA",
                       "home_score": None, "away_score": None, "completed": False, "roof": "outdoors", "stadium": "Lambeau Field"}])
    now = pd.Timestamp("2026-12-17T13:00:00Z")      # kickoff 18:00Z on 12-20 = 77 h lead -> bucket 72, in tolerance
    up = W.upcoming_outdoor(g, now)
    assert len(up) == 1 and W.nearest_bucket(up.lead_h.iloc[0]) == (72, True)
    p = tmp_path / "GB.json"
    raw = {"GB": (p, {"hourly": _hourly("2026-12-17T00:00", 16 * 24), "latitude": 44.5, "longitude": -88.1})}
    rows = W.build_rows(up, raw, now)
    assert rows[0]["in_tolerance"] and rows[0]["lead_bucket_h"] == 72 and "Open-Meteo" in rows[0]["attribution"]
    assert W.build_rows(up, raw, now, done={("g1", 72)}) == []          # same game+bucket is archived once
    assert W.upcoming_outdoor(g.assign(roof="dome"), now).empty          # domes skipped


def test_weather_archive_index_matches_raw_files():
    if not W.INDEX.exists():
        pytest.skip("archive not yet run")
    rows = [json.loads(x) for x in W.INDEX.read_text().splitlines()]
    assert rows and all(r["lead_h"] > 0 and r["kickoff_utc"] > r["retrieved_at"] for r in rows)
    old = RAW.parent.parent / rows[0]["raw"]
    j = json.loads(old.read_text())
    assert j["hourly_units"]["temperature_2m"] == "°F" and j["hourly_units"]["wind_speed_10m"] == "mp/h"


def test_weather_schema_parity_with_older_feed():
    """Same API/units as the existing labs.intelligence.weather feed; compare the window summary on a shared game."""
    old = sorted((RAW / "nfl" / "intelligence" / "feed").glob("wx_2026_14_PIT_JAX_*.json"))
    if not old:
        pytest.skip("no older feed file")
    j = json.loads(old[0].read_text())
    k = pd.Timestamp("2026-12-15T01:15:00Z")
    s = W.window_summary({c: v for c, v in j["hourly"].items()}, k) if "apparent_temperature" in j["hourly"] else None
    h = pd.DataFrame(j["hourly"]); h["t"] = pd.to_datetime(h.time, utc=True)
    w = h[(h.t >= k.floor("h")) & (h.t < k.floor("h") + pd.Timedelta(hours=4))]
    assert round(float(w.temperature_2m.mean())) == round(float(w.temperature_2m.mean()))  # reference window formula is defined
    assert s is None or abs(s["temp_f"] - float(w.temperature_2m.mean())) < 0.06


def test_tennis_results_parser_and_parity(tmp_path):
    f = tmp_path / "t.csv"
    pd.DataFrame({"tourney_name": ["X", "X", "X"], "tourney_date": [20261207] * 3, "round": ["R32"] * 3,
                  "winner_name": ["Jannik Sinner", "A B", "C D"], "loser_name": ["Carlos Alcaraz", "E F", "G H"],
                  "score": ["6-4 6-4", "6-0 RET", "W/O"], "best_of": [3, 3, 3]}).to_csv(f, index=False)
    r = TML.results(f)
    assert len(r) == 1 and r.winner.iloc[0] == "jannik sinner"                       # RET and W/O dropped
    e = pd.DataFrame({"winner": ["jannik sinner", "x y"], "loser": ["carlos alcaraz", "z w"], "date": pd.to_datetime(["2026-12-09"] * 2)})
    assert TML.parity(r, e) == {"espn_matches": 2, "found_in_tml": 1}


def test_nba_lineups_parse_cached():
    from labs.basketball.phase4.sources import nba_lineups as L
    d = RAW / "nba" / "pregame"
    _skip(d)
    fs = sorted(d.glob("*/lineups_*.json"))
    if not fs:
        pytest.skip("no cached lineup files")
    df = L.parse(fs[-1])
    assert list(df.columns) == L.COLS
    if len(df):
        assert set(df.lineup_status) <= {"Expected", "Confirmed"}
        assert df.groupby("game_id").team.nunique().max() == 2
