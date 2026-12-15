"""Regression: suspended/resumed MLB games must not leak later information into workload or participation features.
Fixture: 2018 Retrosheet, restricted to 2018-05-10..2018-06-25 (covers WAS201805150, suspended 05-15, resumed 06-18)."""
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from labs.baseball.phase2 import data as D
from labs.baseball.phase2 import participation as P
from labs.baseball.phase2 import workload as W
from labs.baseball.phase3 import corrected as C

CUT = pd.Timestamp("2018-05-25")  # inside the suspension window
LO, HI = pd.Timestamp("2018-05-10"), pd.Timestamp("2018-06-25")


@lru_cache(maxsize=None)
def _raw():
    try:
        with C.years(2018, 2018):
            pa, bat, g = D.plate_appearances(), D.batting(), D.games()
            throw = D.players().throw.to_dict()
            tg = P.team_games(g)
    except Exception:
        pytest.skip("Retrosheet raw data not available")
    d = lambda x: pd.to_datetime(x.astype(str), format="%Y%m%d") if np.issubdtype(x.dtype, np.integer) else x
    # keep every game whose original date is in the window (suspended game included)
    keep = lambda t, col: t[(d(t[col]) >= LO) & (d(t[col]) <= HI)].reset_index(drop=True)
    return keep(pa, "date"), keep(bat, "date"), keep(g, "date"), keep(tg, "date"), throw


def _tables(corrected, scramble):
    pa, bat, g, tg, throw = _raw()
    rng = np.random.default_rng(1)
    bad = set(C.suspended().gid)
    if corrected:
        pa, bat, tg = pa[~pa.gid.isin(bad)], bat[~bat.gid.isin(bad)], tg[~tg.gid.isin(bad)]
    if scramble:  # destroy every outcome whose information is only complete after CUT (true date)
        pa = pa.copy()
        late = C.true_date(pa.gid, pa.date) > np.datetime64(CUT)
        pa.loc[late, ["nump", "cls"]] = 0
        bat = bat.copy()
        tb = C.true_date(bat.gid, bat.date) > np.datetime64(CUT)
        for c in ("b_pa", "b_seq", "b_lp"):
            bat.loc[tb, c] = rng.permutation(bat.loc[tb, c].to_numpy())
    st = W.starts_table(tg, pa)
    cand = P.candidates(tg, bat, throw)
    e = st[st.date <= CUT].drop(columns=["bf", "k"]).sort_values(["gid", "team"]).reset_index(drop=True)
    gids = set(tg.gid[tg.date <= CUT])
    c = cand[cand.gid.isin(gids)].drop(columns="started").sort_values(["gid", "team", "id"]).reset_index(drop=True)
    return e, c


def test_corrected_tables_have_no_suspended_game():
    pa, bat, g, tg, _ = _raw()  # skips cleanly when the Retrosheet raw data is absent
    bad = set(C.suspended().gid)
    assert len(bad) == 36
    assert bad & set(g.gid)  # the fixture does contain a suspended game
    with C.years(2018, 2018):
        assert not set(C.games().gid) & bad
        assert not set(C.plate_appearances().gid) & bad
        assert not set(C.batting().gid) & bad


def test_features_before_cut_ignore_later_information():
    for a, b in zip(_tables(True, False), _tables(True, True)):
        pd.testing.assert_frame_equal(a, b)


def test_uncorrected_pipeline_does_leak_so_the_test_has_power():
    a, _ = _tables(False, False)
    b, _ = _tables(False, True)
    assert not a.equals(b)
