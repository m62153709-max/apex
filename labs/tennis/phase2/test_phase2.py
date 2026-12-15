"""Leakage and numerics checks for the Phase II state models."""
import numpy as np

from labs.tennis.markov import match_dist
from labs.tennis.phase2 import model as P

SS = {"v0": 0.01, "vsurf": 0.001, "q": 1e-5, "tau2": 0.025, "vcourt": 0.005, "entry": 0.05}
ELO = {"c": 250, "mov": 1.0, "idle": 0.85, "smult": 1.5}


def test_future_results_do_not_change_earlier_values():
    d = P.matches("atp").iloc[:6000].copy()
    cut = 4000
    e = d.copy()
    later = e.index >= cut
    e.loc[later, ["w", "l"]] = e.loc[later, ["l", "w"]].to_numpy()
    e.loc[later, "w_1stWon"] = e.loc[later, "w_1stWon"] * 0.5
    # orientation is alphabetical, so swapping winner and loser leaves player A unchanged
    for run in (lambda x: P.run_elo(x, ELO)[0], lambda x: P.run_ss(P.ss_rows(x), SS)[0]):
        a, b = run(d), run(e)
        assert np.allclose(a[:cut + 1], b[:cut + 1])
        assert not np.allclose(a, b)


def test_tables_match_exact_chain():
    T = P.tables()
    pa, pb = 0.643, 0.587
    eta = lambda p: np.array([[np.log(p / (1 - p))]])
    for k, (bo, tb) in enumerate(P.KEYS):
        got = P.integrate(T, np.array([k]), eta(pa), eta(pb), np.ones(1), (0, 1))[0]
        exact = match_dist(pa, pb, bo, tb)
        assert abs(got[0] - exact[0]) < 2e-3 and abs(got[1] - exact[1]) < 2e-3


def test_anchor_hits_target():
    T = P.tables()
    pred = np.array([[0.55, 0.45, 0.04, 0.04, 0.0]] * 3)
    key = np.zeros(3, int)
    target = np.array([0.2, 0.5, 0.9])
    shift = P.anchor_shift(T, key, pred, target, 2.0, 0.0)
    got = P.distributions(T, key, pred, 2.0, 0.0, 7, shift)[0]
    assert np.abs(got - target).max() < 0.01
