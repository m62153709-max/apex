"""Run: uv run pytest labs/tennis -q"""
import numpy as np
import pytest
from labs.tennis import markov


@pytest.mark.parametrize("pa,pb,bo,tb", [(0.65, 0.60, 3, 7), (0.70, 0.68, 5, 10), (0.55, 0.52, 3, 10)])
def test_analytic_matches_monte_carlo(pa, pb, bo, tb):
    n = 40_000
    p, dec, pmf = markov.match_dist(pa, pb, bo, tb)
    sp, sdec, games = markov.simulate(pa, pb, bo, n, seed=1, final_tb=tb)
    assert abs(pmf.sum() - 1) < 1e-9
    se = 0.5 / np.sqrt(n)
    assert abs(p - sp) < 4 * se
    assert abs(dec - sdec) < 4 * se
    k = np.arange(len(pmf))
    mean = (k * pmf).sum()
    sd = np.sqrt(((k - mean) ** 2 * pmf).sum())
    assert abs(mean - games.mean()) < 4 * sd / np.sqrt(n)
    assert np.abs(np.cumsum(pmf) - np.cumsum(np.bincount(games, minlength=len(pmf)) / n)).max() < 0.012


def test_symmetry():
    a = markov.match_dist(0.66, 0.61, 3, 7)
    b = markov.match_dist(0.61, 0.66, 3, 7)
    assert abs(a[0] + b[0] - 1) < 1e-9
    assert np.allclose(a[2], b[2])
