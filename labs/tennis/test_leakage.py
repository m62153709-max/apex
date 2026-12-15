"""Flipping the result of the last-processed matches must not change their own pre-match features."""
import numpy as np
import pytest

from labs.tennis import common as C

ELO = {"k_overall": 150, "k_surface": 150, "w_surface": 0.4}
SR = {"prior": 800, "half_life": 180, "surface_prior": 5000}


def swap(d, i):
    d = d.copy()
    for a, b in [("w", "l"), ("winner_name", "loser_name"), ("winner_rank", "loser_rank"),
                 ("winner_rank_points", "loser_rank_points"), ("winner_age", "loser_age"),
                 ("w_svpt", "l_svpt"), ("w_1stWon", "l_1stWon"), ("w_2ndWon", "l_2ndWon")]:
        d.loc[i, [a, b]] = d.loc[i, [b, a]].to_numpy().copy()
    return d


@pytest.mark.parametrize("tour", ["atp", "wta"])
def test_features_do_not_see_current_or_future_results(tour):
    if not (C.RAW / "tennis" / "tmlweb" / f"{tour}_2026.csv").exists():
        pytest.skip("run labs.tennis.download first")
    d = C.load(tour).iloc[:6000].reset_index(drop=True)
    base, _ = C.build(d, ELO, SR)
    cut = 5000
    flipped, _ = C.build(swap(d, cut), ELO, SR)
    cols = C.FEATURES + ["spa", "spb", "elo_blend"]
    assert np.allclose(base[cols].iloc[:cut + 1], flipped[cols].iloc[:cut + 1])
    assert base.y.iloc[cut] == 1 - flipped.y.iloc[cut]
    truncated, _ = C.build(d.iloc[:cut + 1], ELO, SR)
    assert np.allclose(base[cols].iloc[:cut + 1], truncated[cols])
