"""MATH-E22..E24 (parameter uncertainty in tennis and runs simulators), Monte Carlo convergence and tail checks.

Descriptive results go to labs/mathematics/results_sim.json.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm

from apex import EXPORT, PROCESSED, SEED, experiment, metrics as M
from labs.baseball.runs import discrete_scores, pmf_nb, KMAX
from labs.tennis.experiments import final_tb
from labs.tennis.markov import match_dist, simulate
from labs.mathematics.common import HERE, save, md

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(15)
GH_W = GH_W / GH_W.sum()
GRID = np.round(np.arange(0.30, 0.9001, 0.01), 2)


class Grid:
    """Bilinear interpolation of (p_match, games pmf) over serve-point probabilities."""
    def __init__(self):
        self.cache = {}

    def node(self, key, i, j):
        k = (key, i, j)
        if k not in self.cache:
            p, _, pmf = match_dist(float(GRID[i]), float(GRID[j]), *key)
            v = np.zeros(67)
            v[0] = p
            v[1:1 + len(pmf)] = pmf
            self.cache[k] = v
        return self.cache[k]

    def __call__(self, pa, pb, key):
        def loc(x):
            x = min(max(x, GRID[0]), GRID[-1] - 1e-9)
            t = (x - GRID[0]) / 0.01
            i = min(int(t), len(GRID) - 2)
            return i, t - i
        i, u = loc(pa)
        j, v = loc(pb)
        return ((1 - u) * (1 - v) * self.node(key, i, j) + u * (1 - v) * self.node(key, i + 1, j)
                + (1 - u) * v * self.node(key, i, j + 1) + u * v * self.node(key, i + 1, j + 1))

    def mixed(self, pa, pb, key, tau):
        if tau == 0:
            return self(pa, pb, key)
        return sum(w * self(pa + tau * x, pb - tau * x, key) for x, w in zip(GH_X, GH_W))


def tennis(tour, eid, src, games_src, extra):
    meta, d = experiment.load(src)
    f = pd.read_parquet(PROCESSED / "tennis" / f"{tour}_features.parquet").set_index("event_id").loc[d.event_id]
    rows = [(a, b, (int(bo), final_tb(lv, s, bo))) for a, b, bo, lv, s in
            zip(f.spa, f.spb, f.best_of, f.level, f.season)]
    g = Grid()
    v = (d.split == "val").to_numpy()
    y = d.y.to_numpy(float)
    predict = lambda tau, m: np.array([g.mixed(*rows[i], tau)[0] for i in np.flatnonzero(m)])
    taus = [0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08]
    val_ll = {t: M.log_loss(y[v], predict(t, v)) for t in taus}
    tau = min(val_ll, key=val_ll.get)
    every = np.ones(len(d), bool)
    out = d[["event_id", "event_time", "season", "split", "y"]].copy()
    out["p__markov_point"] = np.clip(predict(0, every), 1e-6, 1 - 1e-6)
    out["p__markov_uncertain"] = np.clip(predict(tau, every), 1e-6, 1 - 1e-6)
    lab = experiment.load(src)[1].set_index("event_id").loc[d.event_id]
    out["p__lab_markov_recal"] = lab["p__markov_recal"].to_numpy(float)
    save(eid, meta, "tennis", f"{tour.upper()} Markov simulator with serve-skill uncertainty", "binary", out,
         "markov_point", "markov_uncertain",
         {"markov_point": md("lab serve/return point probabilities, no uncertainty"),
          "markov_uncertain": md("gap uncertainty delta~N(0,tau^2), tau on val", "medium",
                                 {"tau": tau, "val_log_loss": {str(k): round(x, 5) for k, x in val_ll.items()}}),
          "lab_markov_recal": md("lab's val-recalibrated Markov probability (added after first test look, for context)")},
         ["MATH-H05"], 0.002, "simstudy",
         "Single tau for all players and surfaces; independent of sample size behind each serve estimate; "
         "test block already scored by the tennis lab. The match-winner gain is against the raw simulator only: "
         "the lab's simple recalibration (lab_markov_recal, column added after the first test run) scores at least as well.")
    # total games: discrete coverage and log score on the games experiment events
    _, e = experiment.load(games_src)
    pos = pd.Series(np.arange(len(d)), index=d.event_id)
    e = e[e.event_id.isin(d.event_id) & (e.split == "test")]
    games = pd.read_parquet(PROCESSED / "tennis" / f"{tour}_features.parquet").set_index("event_id").loc[e.event_id, "games"]
    yg = games.to_numpy().astype(int)
    losses = {}
    for name, t in (("point", 0), ("uncertain", tau)):
        pm = np.array([g.mixed(*rows[pos[i]], t)[1:] for i in e.event_id])
        pm = pm / pm.sum(1, keepdims=True)
        cdf = np.cumsum(pm, 1)
        yy = np.minimum(yg, 65)
        r = {"n": int(len(yy)), "log_score": float(-np.log(np.maximum(pm[np.arange(len(yy)), yy], 1e-12)).mean()),
             "crps": float(((cdf - (np.arange(66)[None, :] >= yy[:, None])) ** 2).sum(1).mean())}
        py = pm[np.arange(len(yy)), yy]
        losses[name] = -np.log(np.maximum(py, 1e-12))
        pit = cdf[np.arange(len(yy)), yy] - np.random.default_rng(SEED).random(len(yy)) * py
        for lvl in (0.5, 0.8, 0.95):
            r[f"pit_coverage{int(lvl * 100)}"] = float(np.mean(np.abs(pit - 0.5) <= lvl / 2))
        extra[f"{tour}_games_{name}"] = r
    days = pd.to_datetime(e.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    extra[f"{tour}_games_uncertain"]["log_score_delta_ci95"] = M.paired_bootstrap(
        losses["uncertain"] - losses["point"], days)["ci95"]


def mixed_nb(mu, r, tau):
    if tau == 0:
        return pmf_nb(mu, r)
    return sum(w * pmf_nb(mu * np.exp(tau * x - tau ** 2 / 2), r) for x, w in zip(GH_X, GH_W))


def runs(extra):
    meta, d = experiment.load("MLB-E02")
    r = json.loads((PROCESSED / "mlb" / "runs_results.json").read_text())["r_train"]
    mu, y = d["mu__negbin"].to_numpy(float), d.y.to_numpy(float)
    v = (d.split == "val").to_numpy()
    yi = np.minimum(y.astype(int), KMAX)
    score = lambda t, m: float(-np.log(np.maximum(mixed_nb(mu[m], r, t)[np.arange(m.sum()), yi[m]], 1e-12)).mean())
    taus = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
    val = {t: score(t, v) for t in taus}
    tau = min(val, key=val.get)
    out = d[["event_id", "event_time", "season", "split", "y"]].copy()
    for name, t in (("negbin", 0), ("negbin_uncertain", tau)):
        out[f"mu__{name}"] = mu
        out[f"sigma__{name}"] = np.sqrt(mu + mu ** 2 * ((1 + 1 / r) * np.exp(t ** 2) - 1))
        extra[f"runs_{name}"] = discrete_scores(mixed_nb(mu[~v], r, t), y[~v])
    save("MATH-E24", meta, "mlb", "Runs simulator with mean-parameter uncertainty", "continuous", out,
         "negbin", "negbin_uncertain",
         {"negbin": md("lab NegBin mean, r from training"),
          "negbin_uncertain": md("lognormal mean uncertainty, tau on val log score", "medium",
                                 {"tau": tau, "r": r, "val_log_score": {str(k): round(x, 5) for k, x in val.items()}})},
         ["MATH-H06"], 0.005, "simstudy",
         "r already estimated from outcomes so it absorbs much parameter noise; scorer CRPS is a Gaussian "
         "approximation (discrete scores in labs/mathematics/results_sim.json).")


def convergence():
    rng = np.random.default_rng(SEED)
    sims = {s: json.loads((EXPORT / "sports" / f"{s}.json").read_text())["simulator"]
            for s in ("nba", "ncaam", "nfl", "tennis", "mlb")}
    out = []

    def study(sport, quantity, exact, draw, ns, reps):
        for n in ns:
            est = np.array([draw(n) for _ in range(reps)])
            out.append({"simulator": sport, "quantity": quantity, "N": n, "reps": reps, "exact": float(exact),
                        "mean_estimate": float(est.mean()), "empirical_se": float(est.std(ddof=1)),
                        "binomial_se": float(np.sqrt(exact * (1 - exact) / n))})

    ns = [100, 1000, 10000, 100000]
    for s in ("nba", "ncaam", "nfl"):
        c = sims[s]
        t = sorted(c["teams"], key=lambda x: -x["rating"])
        mu, sd = t[0]["rating"] - t[1]["rating"] + c["home_adv"], c["sigma_margin"]
        for q, thr in (("p_home_win", 0.0), ("p_margin_over_20", 20.0)):
            study(s, q, 1 - norm.cdf((thr - mu) / sd), lambda n: np.mean(rng.normal(mu, sd, n) > thr), ns, 200)
    c = sims["mlb"]
    a, b = c["teams"][0], c["teams"][1]
    muh = c["base_runs"] * a["off_mult"] * b["def_mult"] * c["home_mult"]
    mua = c["base_runs"] * b["off_mult"] * a["def_mult"]
    r = c["dispersion_r"]
    k = np.arange(80)
    ph, pa = (nbinom.pmf(k, r, r / (r + m)) for m in (muh, mua))
    joint = np.outer(ph, pa)
    i, j = np.indices(joint.shape)

    def draw_runs(n):
        return rng.negative_binomial(r, r / (r + muh), n), rng.negative_binomial(r, r / (r + mua), n)

    def win(n):
        h, v = draw_runs(n)
        return np.mean((h > v) + 0.5 * (h == v))
    exact = joint[i > j].sum() + 0.5 * joint[i == j].sum()
    study("mlb", "p_home_win", exact, win, ns, 200)
    study("mlb", "p_total_20_plus", joint[i + j >= 20].sum(), lambda n: np.mean(sum(draw_runs(n)) >= 20), ns, 200)
    c = sims["tennis"]
    A, B = c["players"][0], c["players"][1]
    spa = c["tour_spw"]["Hard"] + A["serve"]["Hard"] - B["return"]["Hard"]
    spb = c["tour_spw"]["Hard"] + B["serve"]["Hard"] - A["return"]["Hard"]
    seeds = iter(range(SEED, SEED + 10000))
    study("tennis", "p_match_win", match_dist(spa, spb, 3, 7)[0],
          lambda n: simulate(spa, spb, 3, n, seed=next(seeds))[0], [100, 1000, 10000], 40)
    return out


def tails():
    rng_days = lambda d: pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    out = []

    def row(label, d, stat, obs, exp):
        b = M.paired_bootstrap(obs.astype(float) - exp, rng_days(d))
        out.append({"model": label, "statistic": stat, "n": int(len(d)), "observed": float(obs.mean()),
                    "predicted": float(np.mean(exp)), "diff_ci95": b["ci95"]})

    for eid, m, label, thr in (("BB-E02", "ridge_full", "NBA ridge", (20, 30, 40)),
                               ("BB-E07", "ridge_full", "NCAAM ridge", (20, 30, 40)),
                               ("NFL-E05", "ridge_margin", "NFL ridge", (17, 24, 31)),
                               ("MATH-E19", "kalman", "NBA kalman", (20, 30, 40)),
                               ("MATH-E17", "kalman", "NFL kalman", (17, 24, 31))):
        _, d = experiment.load(eid)
        d = d[d.split == "test"]
        y, mu, s = (d[c].to_numpy(float) for c in ("y", f"mu__{m}", f"sigma__{m}"))
        z = (y - mu) / s
        for k in (1.96, 2.576, 3.0):
            row(label, d, f"|z|>{k}", np.abs(z) > k, np.full(len(d), 2 * norm.sf(k)))
        for t in thr:
            row(label, d, f"|margin|>={t}", np.abs(y) >= t,
                norm.sf((t - 0.5 - mu) / s) + norm.cdf((-t + 0.5 - mu) / s))
    _, d = experiment.load("MLB-E02")
    d = d[d.split == "test"].copy()
    r = json.loads((PROCESSED / "mlb" / "runs_results.json").read_text())["r_train"]
    mu, y = d["mu__negbin"].to_numpy(float), d.y.to_numpy(float)
    for t in (10, 12, 15):
        row("MLB negbin team runs", d, f"runs>={t}", y >= t, nbinom.sf(t - 1, r, r / (r + mu)))
    d["gid"] = d.event_id.str[:-2]
    d["side"] = d.event_id.str[-1]
    w = d.pivot(index="gid", columns="side", values=["y", "mu__negbin", "event_time"])
    games = pd.DataFrame({"event_time": w[("event_time", "h")]})
    pm = {s: pmf_nb(w[("mu__negbin", s)].to_numpy(float), r) for s in ("h", "a")}
    total = (w[("y", "h")] + w[("y", "a")]).to_numpy(float)
    conv = np.array([np.convolve(a, b) for a, b in zip(pm["h"], pm["a"])])
    for t in (15, 20, 25):
        row("MLB negbin game total (independent teams)", games, f"total>={t}", total >= t, conv[:, t:].sum(1))
    corr = float(np.corrcoef(w[("y", "h")].to_numpy(float) - w[("mu__negbin", "h")].to_numpy(float),
                             w[("y", "a")].to_numpy(float) - w[("mu__negbin", "a")].to_numpy(float))[0, 1])
    return out, corr


def main():
    extra = {}
    tennis("atp", "MATH-E22", "TEN-E03", "TEN-E05", extra)
    tennis("wta", "MATH-E23", "TEN-E04", "TEN-E06", extra)
    runs(extra)
    t, corr = tails()
    (HERE / "results_sim.json").write_text(json.dumps(
        {"discrete_test": extra, "mlb_home_away_residual_corr": corr, "tails": t, "convergence": convergence()},
        indent=1))


if __name__ == "__main__":
    main()
