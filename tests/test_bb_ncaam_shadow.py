"""Shadow candidate ncaam-v3.0-kf: strict pre-game replay equals the cached full-run signals; unseen teams, missing
conference ids, record format, audit status, monitoring hooks. Dry run only (ledger never written)."""
import numpy as np
import pandas as pd
import pytest
from apex import ledger, PROCESSED
from labs.basketball.phase3.ncaam import data as D, kf, shadow, signals

GAMES = None
needs_data = pytest.mark.skipif(
    not ((PROCESSED / "basketball" / "ncaam_games.parquet").exists() and (PROCESSED / "basketball_p3" / "ncaam" / "sig_kf.parquet").exists()),
    reason="requires private processed data (data/processed/basketball*); rebuild with the NCAAM pipeline, see DATA_SOURCES.md")


def games():
    global GAMES
    if GAMES is None:
        GAMES = D.games()
    return GAMES


@pytest.mark.parametrize("day", ["2019-11-12", "2022-02-10", "2024-11-05", "2026-11-24"])
@needs_data
def test_replay_pregame_matches_cached_signals(day):
    ref = pd.read_parquet(D.P3 / "sig_kf.parquet").set_index("gid")
    now = pd.Timestamp(day, tz="America/New_York").tz_convert("UTC")                       # only results strictly before this instant are known
    g = shadow.prepare(games(), now)
    season = int(g[g.date_et == day].season.iloc[0])
    r = kf.run(g, signals.best("kf"), until_season=season)
    rows = g[(g.date_et == day) & (g.tip >= now)]
    assert len(rows) > 5
    a = r.loc[rows.index, "mu"].to_numpy()
    b = ref.loc[games().set_index("game_id").loc[rows.game_id, "gid"].to_numpy(), "mu"].to_numpy()
    assert np.allclose(a, b, atol=1e-9), np.abs(a - b).max()


@needs_data
def test_shadow_slate_unseen_team_missing_conference_and_records():
    g = games().copy()
    now = pd.Timestamp("2026-11-25 12:00", tz="UTC")
    nxt = g[(g.tip > now + pd.Timedelta(minutes=30)) & (g.tip < now + pd.Timedelta(hours=40))].index
    assert len(nxt) > 10
    i = nxt[0]
    g.loc[i, "away_id"] = 9_999_999                           # team never seen
    g.loc[i, "away_conference_id"] = np.nan
    g.loc[nxt[1], "home_conference_id"] = np.nan              # missing conference only
    out = shadow.shadow_ncaam(g, now)
    assert len(out) > 10
    key = f"ncaam-{int(g.loc[i, 'game_id'])}"
    v = out[key]
    assert v["new_away"] and v["missing_conference"] and not v["in_eligible_population"]
    for v in out.values():
        assert 0 < v["p_home_v3"] < 1 and v["margin_sd"] > 5 and v["margin_q05"] < v["margin_mean"] < v["margin_q95"]
    recs = shadow.records(g, now, shadow=out)
    assert recs and all(r["model_version"] == "ncaam-v3.0-kf" for r in recs)
    for r in recs:
        assert not [k for k in ledger.REQUIRED if k not in r]
        lim = " ".join(r["limitations"])
        assert "BB-E50" in lim and "BB-E57" in lim and "NOT statistically established" in lim and "non-conference" in lim
        assert pd.Timestamp(r["information_cutoff"]) <= now


@needs_data
def test_no_look_ahead_future_results_ignored():
    g = games().copy()
    now = pd.Timestamp("2026-11-25 12:00", tz="UTC")
    fut = g.tip > now
    g2 = g.copy()
    g2.loc[fut & g2.completed, ["home_score", "away_score"]] += 7      # corrupt every future result
    a = shadow.shadow_ncaam(g, now)
    b = shadow.shadow_ncaam(g2, now)
    assert a.keys() == b.keys() and all(abs(a[k]["p_home_v3"] - b[k]["p_home_v3"]) < 1e-12 for k in a)


def test_monitoring_hooks():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 400)
    y = (rng.uniform(size=400) < p).astype(float)
    rep = shadow.calibration_report(p, y, nonconf=rng.uniform(size=400) < .4, p_v2=np.clip(p + 0.01, 0, 1))
    assert rep["n"] == 400 and rep["ece"] < 0.1 and "nonconference" in rep and shadow.drift_flags(rep) == []
    bad = shadow.calibration_report(np.full(400, 0.9), y)
    assert shadow.drift_flags(bad)
    assert shadow.drift_flags(shadow.calibration_report(p[:20], y[:20])) == []
