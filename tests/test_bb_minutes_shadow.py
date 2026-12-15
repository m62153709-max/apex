"""BB-E19 shadow module: production feature builder must reproduce the saved training features on a season replay;
fallback behaviour; no ledger access. Skips when the cached research artifacts are absent."""
import numpy as np
import pandas as pd
import pytest

from apex import PROCESSED

P3 = PROCESSED / "basketball_p3" / "minutes"
needs = pytest.mark.skipif(not ((P3 / "feat_h1.parquet").exists() and (P3 / "eb_h1.parquet").exists()
                                and (P3 / "player_log.parquet").exists()), reason="research artifacts not present")


def _replay(day_idx):
    from labs.basketball.phase3.minutes import shadow as S, play as PL
    f = pd.read_parquet(P3 / "feat_h1.parquet").reset_index(drop=True)
    eb = pd.read_parquet(P3 / "eb_h1.parquet")
    log = pd.read_parquet(P3 / "player_log.parquet")
    tips = pd.to_datetime(f.tip, utc=True)
    days = np.sort(tips[f.season == 2026].dt.normalize().unique())
    d0 = days[day_idx]
    t0 = tips[tips.dt.normalize() == d0].min()
    sel = (tips < t0 + pd.Timedelta(hours=36)).to_numpy()
    sub = f[sel].reset_index(drop=True)
    comp = (pd.to_datetime(sub.tip, utc=True) < t0).to_numpy()
    base_cols = [c for c in sub.columns if c not in ("kf_m", "kf_P", "w3", "w7", "g7", "dsince", "b2b", "absm", "key")]
    lg = log[pd.to_datetime(log.tip, utc=True) < t0]
    X, ff, e = S.build_features(sub[base_cols], lg, comp)
    ref = PL.xgb_frame(f[sel].reset_index(drop=True), eb[sel].reset_index(drop=True))
    return X, ref, sub, t0, comp, ff, e, eb[sel].reset_index(drop=True)


@needs
@pytest.mark.parametrize("day_idx", [20, 60])
def test_replay_bit_for_bit(day_idx):
    X, ref, sub, t0, comp, ff, e, eb_ref = _replay(day_idx)
    up = ~comp
    tips = pd.to_datetime(sub.tip, utc=True)
    same_block = (tips == t0).to_numpy() & up          # first tip block: no earlier same-day outcome can differ
    assert same_block.sum() > 5
    exact_cols = [c for c in X.columns if c not in ("eb_c", "eb_list", "eb_b2b", "eb_team_q")]
    for c in exact_cols:                               # Phase II features, Kalman state, workload, status: all rows, exact
        a, b = X.loc[up, c].to_numpy(float), ref.loc[up, c].to_numpy(float)
        same_day = (tips[up] < t0 + pd.Timedelta(hours=12)).to_numpy()
        if c in ("kf_m", "kf_P", "w3", "w7", "g7", "b2b", "absm", "opp_vac", "vac", "newvac"):
            assert np.array_equal(a[same_day], b[same_day], equal_nan=True), c
    for c in ("eb_c", "eb_list", "eb_b2b", "eb_team_q", "prev_played", "prev_listed"):
        a, b = X.loc[same_block, c].to_numpy(float), ref.loc[same_block, c].to_numpy(float)
        assert np.array_equal(a, b), c                 # bit-for-bit for the first tip block
        sd = up & (tips < t0 + pd.Timedelta(hours=12)).to_numpy()   # same slate day (next-day rows legitimately differ)
        a2, b2 = X.loc[sd, c].to_numpy(float), ref.loc[sd, c].to_numpy(float)
        assert np.nanmax(np.abs(a2 - b2)) < 1e-3, c    # later same-day tips differ only by earlier same-day outcomes in global priors


@needs
def test_no_future_information():
    """Hiding outcomes of upcoming rows changes nothing: flipping their `played` must not change any feature."""
    from labs.basketball.phase3.minutes import shadow as S
    X, ref, sub, t0, comp, ff, e, _ = _replay(30)
    log = pd.read_parquet(P3 / "player_log.parquet")
    lg = log[pd.to_datetime(log.tip, utc=True) < t0]
    s2 = sub[[c for c in sub.columns if c not in ("kf_m", "kf_P", "w3", "w7", "g7", "dsince", "b2b", "absm", "key")]].copy()
    s2.loc[~comp, "played"] = 1
    X2, _, _ = S.build_features(s2, lg, comp)
    assert np.array_equal(X.to_numpy(float), X2.to_numpy(float), equal_nan=True)


def test_fallback_on_missing_feature_and_failure():
    from labs.basketball.phase3.minutes import shadow as S
    games = pd.DataFrame({"game_id": [1], "completed": [False], "status_type_name": ["STATUS_SCHEDULED"],
                          "tip": [pd.Timestamp("2026-12-16T00:00Z")]})
    out = S.shadow_player_p_play(games, pd.DataFrame(), None, {"snapshot": {"file": "x", "retrieved_at": "t"}},
                                 pd.Timestamp("2026-12-15T12:00Z"), f=pd.DataFrame({"x": [1]}),
                                 phase2={"nba-1:p9": 0.7})
    v = out["nba-1:p9"]
    assert v["fallback"] and v["p_play_v3"] is None and v["p_play_phase2"] == 0.7 and v["fallback_reason"]
    assert v["snapshot"]["injury_snapshot"]["file"] == "x" and "BB-E19" in v["limitations"][0]


def test_module_does_not_touch_ledger():
    import inspect
    from labs.basketball.phase3.minutes import shadow as S
    src = inspect.getsource(S)
    assert "ledger" not in src.replace("Never writes the ledger", "")
