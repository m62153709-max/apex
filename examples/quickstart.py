"""Quickstart: rate teams, score forecasts with proper scoring rules, bootstrap a confidence interval.

    uv run python examples/quickstart.py

Runs on synthetic data only (no downloads, no private files). It mirrors the evaluation recipe used across APEX:
a strictly chronological pass (each game is predicted BEFORE its result updates the ratings), proper scoring rules from
`apex.metrics`, and a paired date-clustered bootstrap for the difference between two forecasters.

World: 20 teams whose true strengths follow a random walk (so a static model is mis-specified), a home advantage, and
Gaussian game margins. Models: a constant home-win-rate baseline, an Elo-style rating, and a Kalman (local-level) rating.
The synthetic world says nothing about real sports; it only shows the machinery.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere without installing
from apex import metrics as M  # noqa: E402

N_TEAMS, N_DAYS, SEED = 20, 400, 7
HOME_ADV, NOISE_SD, DRIFT_SD, SPREAD_SD = 2.5, 11.0, 0.35, 4.0


def simulate(rng):
    strength = rng.normal(0, SPREAD_SD, N_TEAMS)
    games = []
    for day in range(N_DAYS):
        order = rng.permutation(N_TEAMS)
        for h, a in zip(order[0::2], order[1::2]):  # 10 games per day, every team plays once
            margin = strength[h] - strength[a] + HOME_ADV + rng.normal(0, NOISE_SD)
            games.append((day, h, a, margin))
        strength = strength + rng.normal(0, DRIFT_SD, N_TEAMS)  # latent drift between days
    return games


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def run_elo(games, k=0.06, hca=2.5, scale=NOISE_SD * 0.9):
    """Margin-based Elo: rating in points; P(home win) = sigmoid(diff / scale); update by the margin residual."""
    r = np.zeros(N_TEAMS)
    p = []
    for day, h, a, m in games:
        d = r[h] - r[a] + hca
        p.append(sigmoid(d / scale))  # forecast first ...
        err = m - d
        r[h] += k * err  # ... then update
        r[a] -= k * err
    return np.array(p)


def run_kalman(games, q=0.12, r_obs=NOISE_SD**2, hca=2.5, p0=SPREAD_SD**2):
    """Local-level Kalman filter (diagonal): theta_t random walk with variance q per day; margin = theta_h - theta_a + hca + e.
    The predictive win probability integrates the filter's own uncertainty."""
    th = np.zeros(N_TEAMS)
    P = np.full(N_TEAMS, p0)
    p, last = [], 0
    for day, h, a, m in games:
        if day != last:
            P += q * (day - last)
            last = day
        mu, s2 = th[h] - th[a] + hca, P[h] + P[a] + r_obs
        p.append(sigmoid(mu / np.sqrt(s2) * 1.702))  # probit-style logistic approximation of Phi(mu / sd)
        gain_h, gain_a = P[h] / s2, P[a] / s2
        th[h] += gain_h * (m - mu)
        th[a] -= gain_a * (m - mu)
        P[h] *= 1 - gain_h
        P[a] *= 1 - gain_a
    return np.array(p)


def main():
    rng = np.random.default_rng(SEED)
    games = simulate(rng)
    day = np.array([g[0] for g in games])
    y = np.array([float(g[3] > 0) for g in games])
    warm = N_DAYS // 4 * (N_TEAMS // 2)  # score only the last 75% of games: the first quarter is warm-up
    sl = slice(warm, None)
    yt, dt = y[sl], day[sl]

    base = np.full(len(y), y[:warm].mean())  # baseline: home win rate over the warm-up block
    models = {"home-rate baseline": base, "Elo": run_elo(games), "Kalman": run_kalman(games)}

    print(f"{len(games)} synthetic games, {len(yt)} scored (chronological, forecast before update)\n")
    print(f"{'model':<20}{'log loss':>10}{'Brier':>10}{'accuracy':>10}{'ECE':>8}")
    for name, p in models.items():
        pt = p[sl]
        print(f"{name:<20}{M.log_loss(yt, pt):>10.4f}{M.brier(yt, pt):>10.4f}{M.accuracy(yt, pt):>10.3f}{M.ece(yt, pt):>8.3f}")

    print("\nPaired difference in per-game log loss (negative = first model better), 95% CI by resampling whole days:")
    for a, b in (("Elo", "home-rate baseline"), ("Kalman", "home-rate baseline"), ("Kalman", "Elo")):
        diff = M.log_loss_each(yt, models[a][sl]) - M.log_loss_each(yt, models[b][sl])
        r = M.paired_bootstrap(diff, dt, n_boot=2000)
        verdict = "interval excludes 0" if r["ci95"][0] > 0 or r["ci95"][1] < 0 else "interval includes 0"
        print(f"  {a} - {b}: {r['mean']:+.4f}  [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  ({r['n_clusters']} days; {verdict})")
    print("\nThis is a synthetic world; nothing here is evidence about any real sport.")


if __name__ == "__main__":
    main()
