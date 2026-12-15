"""Unit tests for labs.mathematics.phase3.lib (simulation recovery and closed-form identities)."""
import numpy as np
import pytest
from scipy.stats import norm, nbinom

from labs.mathematics.phase3.lib import conformal, copula, hier, mc, quantile, statespace as ss


def test_local_level_mle_and_em_recover_and_agree():
    rng = np.random.default_rng(1)
    n, q, r = 3000, 0.04, 1.0
    mu = np.cumsum(rng.normal(0, np.sqrt(q), n))
    y = mu + rng.normal(0, np.sqrt(r), n)
    a = ss.local_level_mle(y)
    b = ss.local_level_em(y, iters=400, tol=1e-10)
    assert abs(a["q"] - q) / q < 0.4 and abs(a["r"] - r) < 0.15
    assert abs(b["q"] - a["q"]) / a["q"] < 0.15
    assert np.all(np.diff(b["loglik_path"]) > -1e-6)           # EM monotone


def test_kalman_loglik_matches_dense_gaussian():
    rng = np.random.default_rng(2)
    n, q, r = 40, 0.3, 0.7
    y = np.cumsum(rng.normal(0, np.sqrt(q), n)) + rng.normal(0, np.sqrt(r), n)
    fm, fp, pm, pv, ll = ss.local_level_filter(y, q, r, m0=0.0, p0=2.0)
    idx = np.arange(n)
    C = 2.0 + q * np.minimum.outer(idx, idx) + r * np.eye(n)    # random walk cov with prior var p0 at t=0
    ref = -0.5 * (n * np.log(2 * np.pi) + np.linalg.slogdet(C)[1] + y @ np.linalg.solve(C, y))
    assert ll == pytest.approx(ref, rel=1e-9)


def _sim_games(n_teams=12, seasons=6, rng=None, q=0.02, r=100.0, hfa=3.0, sd0=4.0):
    rng = rng or np.random.default_rng(3)
    h = rng.normal(0, sd0, n_teams)
    rows = []
    for s in range(seasons):
        h = 0.8 * h + rng.normal(0, 2.0, n_teams)
        for rep in range(8):
            for a in range(n_teams):
                b = rng.integers(0, n_teams)
                if a == b:
                    continue
                h = h + rng.normal(0, np.sqrt(q), n_teams) * 0   # per-game drift applied below
                rows.append((s, a, b, h[a] - h[b] + hfa + rng.normal(0, np.sqrt(r) / 10)))
    return rows


def test_rating_filter_diag_close_to_full_and_mle_recovers_hfa():
    rng = np.random.default_rng(4)
    n, G = 10, 2500
    true = rng.normal(0, 3, n)
    i = rng.integers(0, n, G)
    j = (i + rng.integers(1, n, G)) % n
    y = true[i] - true[j] + 2.5 + rng.normal(0, 6, G)
    season = np.zeros(G, int)
    home = np.ones(G)
    prm = ss.Params(q=0.0, r=36.0, hfa=2.5, rho=1.0, tau=0.0, p0=9.0)
    m1, v1 = ss.run_gaussian(i, j, y, home, season, n, prm)
    m2, v2 = ss.run_gaussian(i, j, y, home, season, n, prm, full_cov=True)
    assert np.mean((m1[500:] - m2[500:]) ** 2) < 0.3
    fit, nll, _ = ss.fit_filter(i, j, y, home, season, n, free=("r", "hfa", "p0"), start=dict(q=0.0, rho=1.0, tau=0.0))
    assert abs(fit.hfa - 2.5) < 0.6 and abs(fit.r - 36) / 36 < 0.2


def test_dynamic_filter_detects_drift():
    rng = np.random.default_rng(5)
    n, G, q = 8, 6000, 0.15
    h = rng.normal(0, 2, n)
    i, j, y = [], [], []
    for g in range(G):
        a, b = rng.choice(n, 2, replace=False)
        h = h + rng.normal(0, np.sqrt(q / 2), n)               # ~ q per team per two games
        i.append(a); j.append(b); y.append(h[a] - h[b] + rng.normal(0, 3))
    i, j, y = np.array(i), np.array(j), np.array(y)
    z = np.zeros(G); s = np.zeros(G, int)
    dyn, nll_d, _ = ss.fit_filter(i, j, y, z, s, n, free=("q", "r", "p0"), start=dict(rho=1.0, tau=0.0, hfa=0.0))
    sta, nll_s, _ = ss.fit_filter(i, j, y, z, s, n, free=("r", "p0"), start=dict(q=1e-9, rho=1.0, tau=0.0, hfa=0.0))
    assert nll_d < nll_s - 20 and dyn.q > 0.02


def test_logistic_filter_probs_valid_and_calibrated():
    rng = np.random.default_rng(6)
    n, G = 20, 4000
    true = rng.normal(0, 1, n)
    i = rng.integers(0, n, G); j = (i + rng.integers(1, n, G)) % n
    p = 1 / (1 + np.exp(-(true[i] - true[j])))
    y = (rng.random(G) < p).astype(float)
    pp, pl, V = ss.run_logistic(i, j, y, np.zeros(G), np.zeros(G, int), n, ss.Params(q=0.0, p0=1.0))
    assert np.all((pp > 0) & (pp < 1))
    late = slice(2000, None)
    assert abs(pp[late].mean() - y[late].mean()) < 0.03
    assert np.all(np.abs(pp - 0.5) <= np.abs(pl - 0.5) + 1e-12)      # integrating state variance shrinks toward 0.5


def test_hier_gaussian_em_recovers_variances():
    rng = np.random.default_rng(7)
    G, m = 200, 30
    g = np.repeat(np.arange(G), m)
    u = rng.normal(0, 2.0, G)
    X = np.c_[np.ones(G * m), rng.normal(size=G * m)]
    y = X @ [1.0, 0.5] + u[g] + rng.normal(0, 1.5, G * m)
    f = hier.hier_gaussian_em(y, X, g)
    assert abs(np.sqrt(f["su2"]) - u.std()) < 0.1 and abs(np.sqrt(f["se2"]) - 1.5) < 0.1
    assert np.allclose(f["beta"], [1.0, 0.5], atol=0.35)


def test_crossed_ratings_shrinks_and_matches_ridge():
    rng = np.random.default_rng(8)
    n, G = 30, 400
    a = rng.normal(0, 3, n)
    i = rng.integers(0, n, G); j = (i + rng.integers(1, n, G)) % n
    home = rng.integers(0, 2, G).astype(float)
    y = a[i] - a[j] + 2 * home + rng.normal(0, 8, G)
    f = hier.crossed_ratings_em(y, i, j, home, n)
    r, _ = hier.ridge_ratings(y, i, j, home, n, f["lambda"])
    assert np.allclose(f["rating"], r - 0, atol=1e-6) or np.corrcoef(f["rating"], r)[0, 1] > 0.999
    assert abs(np.sqrt(f["su2"]) - 3) < 1.0 and abs(f["hfa"] - 2) < 1.5
    assert np.corrcoef(f["rating"], a)[0, 1] > 0.7


def test_hier_count_laplace_recovers_group_sd():
    rng = np.random.default_rng(9)
    G, m = 300, 25
    g = np.repeat(np.arange(G), m)
    u = rng.normal(0, 0.4, G)
    x = rng.normal(size=G * m)
    X = np.c_[np.ones(G * m), x]
    mu = np.exp(0.5 + 0.3 * x + u[g])
    y = rng.poisson(mu).astype(float)
    f = hier.hier_count_laplace(y, X, g)
    assert abs(np.sqrt(f["su2"]) - 0.4) < 0.07
    assert np.allclose(f["beta"], [0.5, 0.3], atol=0.1)


def test_gaussian_copula_recovers_rho_and_marginals():
    rng = np.random.default_rng(10)
    R = np.array([[1, 0.6], [0.6, 1.0]])
    U = copula.sample_uniforms(R, 40000, rng)
    mu = np.array([6.0, 4.0])
    y = nbinom.ppf(U, n=8, p=8 / (8 + mu))
    lo = np.stack([nbinom.cdf(y[:, k] - 1, 8, 8 / (8 + mu[k])) for k in range(2)], 1)
    hi = np.stack([nbinom.cdf(y[:, k], 8, 8 / (8 + mu[k])) for k in range(2)], 1)
    Uh = np.stack([copula.pit_jitter(y[:, k], hi[:, k], lo[:, k], rng) for k in range(2)], 1)
    Rh = copula.fit_gaussian_copula(Uh)
    assert abs(Rh[0, 1] - 0.6) < 0.03


def test_quantile_irls_matches_empirical_and_pinball_minimal():
    rng = np.random.default_rng(11)
    n = 20000
    x = rng.normal(size=n)
    y = 1 + 2 * x + (1 + 0.5 * np.abs(x)) * rng.standard_t(5, n)
    X = np.c_[np.ones(n), x]
    for tau in (0.1, 0.5, 0.9):
        b = quantile.fit_quantile_irls(X, y, tau, iters=200)
        cover = np.mean(y <= X @ b)
        assert abs(cover - tau) < 0.01
        # perturbation increases check loss
        base = np.mean(np.maximum(tau * (y - X @ b), (tau - 1) * (y - X @ b)))
        alt = np.mean(np.maximum(tau * (y - X @ (b + [0.1, 0])), (tau - 1) * (y - X @ (b + [0.1, 0]))))
        assert alt > base


def test_additive_quantile_fits_nonlinear_and_is_monotone():
    rng = np.random.default_rng(12)
    n = 8000
    x = rng.uniform(-3, 3, (n, 2))
    y = np.sin(x[:, 0]) * 2 + rng.normal(0, 0.5, n)
    taus = [0.1, 0.5, 0.9]
    lin = quantile.AdditiveQuantile(taus).fit(x, y).predict(x)
    add = quantile.AdditiveQuantile(taus, smooth=[0], lam=1.0).fit(x, y).predict(x)
    from apex import metrics as M
    assert M.quantile_crps_each(y, add, taus).mean() < M.quantile_crps_each(y, lin, taus).mean() * 0.8
    assert np.all(np.diff(add, axis=1) >= 0)


def test_rearrangement_never_hurts_pinball():
    rng = np.random.default_rng(13)
    y = rng.normal(size=500)
    q = np.sort(rng.normal(size=(500, 5)), axis=1) + rng.normal(0, 0.5, (500, 5))
    taus = [0.1, 0.3, 0.5, 0.7, 0.9]
    a = mc.pinball_each(y, q, taus).sum()
    b = mc.pinball_each(y, quantile.enforce_monotone(q), taus).sum()
    assert b <= a + 1e-9


def test_conformal_levelwise_restores_coverage():
    rng = np.random.default_rng(14)
    n = 40000
    y = rng.normal(0, 2.0, n)
    levels = np.array([0.1, 0.5, 0.9])
    q = norm.ppf(levels)[None, :] * np.ones((n, 1)) * 1.0 + 0.3      # wrong scale and shift
    cal, te = slice(0, 20000), slice(20000, None)
    d = conformal.levelwise_shift(q[cal], y[cal], levels)
    adj = conformal.apply_shift(q[te], d)
    cov = (y[te][:, None] <= adj).mean(0)
    assert np.all(np.abs(cov - levels) < 0.012)
    raw = (y[te][:, None] <= q[te]).mean(0)
    assert np.abs(raw - levels).max() > 0.05


def test_crps_samples_and_mixture_match_closed_form():
    rng = np.random.default_rng(15)
    y = np.array([0.3, -1.2, 2.0])
    S = rng.normal(0.5, 1.5, (3, 20000))
    z = (y - 0.5) / 1.5
    exact = 1.5 * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    assert np.allclose(mc.crps_samples(y, S), exact, atol=0.02)
    mu = np.tile([[0.0, 1.0, -1.0]], (3, 1)); var = np.tile([[1.0, 2.0, 0.5]], (3, 1))
    comp = rng.choice(3, size=(3, 40000))
    X = rng.normal(np.take_along_axis(mu, comp, 1), np.sqrt(np.take_along_axis(var, comp, 1)))
    assert np.allclose(mc.gaussian_mixture_crps(y, mu, var), mc.crps_samples(y, X), atol=0.02)
    # single component equals the closed form
    assert np.allclose(mc.gaussian_mixture_crps(y, np.full((3, 1), 0.5), np.full((3, 1), 2.25)), exact, atol=1e-9)
