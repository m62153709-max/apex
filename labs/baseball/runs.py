"""MLB-E02/E03: team run distributions (Poisson vs NegBin vs base-out simulation), weather ablation."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson
import statsmodels.api as sm
from apex import RAW, SEED, experiment
from labs.baseball.common import OUT, retro, YEARS
from labs.baseball.games import ATTR, RETRO_SRC, split_of

KMAX = 40
FULL = ["off", "def", "sp", "bp", "park", "home", "temp", "wind"]
EVENTS = ["out", "k", "bb", "1b", "2b", "3b", "hr"]
RESULTS = OUT / "runs_results.json"


def long_table():
    f = pd.read_parquet(OUT / "game_features.parquet")
    frames = []
    for side, opp, home in (("h", "a", 1), ("a", "h", 0)):
        frames.append(pd.DataFrame({
            "gid": f.gid, "date": f.date, "season": f.season, "side": side,
            "y": f.hruns if home else f.vruns,
            "lg": np.log(f.lg_rpg), "off": np.log(f[f"{side}_off"]), "def": np.log(f[f"{opp}_def"]),
            "sp": np.log(f[f"{opp}_sp_ra"]), "bp": np.log(f[f"{opp}_bp_ra"]), "park": np.log(f.park),
            "home": home, "temp": f.temp - 70.0, "wind": f.wind_out}))
    d = pd.concat(frames, ignore_index=True)
    d["split"] = split_of(d.season)
    return d.sort_values(["date", "gid", "side"]).reset_index(drop=True)


def fit_mu(d, cols, mask):
    X = sm.add_constant(d[cols].astype(float), has_constant="add")
    m = sm.GLM(d.y[mask], X[mask], family=sm.families.Poisson(), offset=d.lg[mask]).fit()
    return np.exp(X.to_numpy() @ m.params.to_numpy() + d.lg.to_numpy()), m


def fit_r(y, mu):
    res = minimize_scalar(lambda lr: -nbinom.logpmf(y, np.exp(lr), np.exp(lr) / (np.exp(lr) + mu)).sum(),
                          bounds=(-2, 6), method="bounded")
    return float(np.exp(res.x))


def pmf_poisson(mu):
    p = poisson.pmf(np.arange(KMAX + 1)[None, :], mu[:, None])
    return p / p.sum(1, keepdims=True)


def pmf_nb(mu, r):
    p = nbinom.pmf(np.arange(KMAX + 1)[None, :], r, (r / (r + mu))[:, None])
    return p / p.sum(1, keepdims=True)


def transitions():
    """Empirical base-out transitions per PA outcome, 2016-2021 (training block only)."""
    cols = ["gametype", "pa", "single", "double", "triple", "hr", "hbp", "walk", "k", "outs_pre", "outs_post",
            "br1_pre", "br2_pre", "br3_pre", "br1_post", "br2_post", "br3_post", "runs"]
    d = pd.concat([retro(y, "plays", cols) for y in range(2016, 2022)], ignore_index=True)
    d = d[(d.gametype == "regular") & (d.pa == 1)]
    ev = np.select([d.hr == 1, d.triple == 1, d.double == 1, d.single == 1, (d.walk == 1) | (d.hbp == 1), d.k == 1],
                   [6, 5, 4, 3, 2, 1], 0)
    pre = d.br1_pre.notna() * 1 + d.br2_pre.notna() * 2 + d.br3_pre.notna() * 4
    post = d.br1_post.notna() * 1 + d.br2_post.notna() * 2 + d.br3_post.notna() * 4
    s = (d.outs_pre.astype(int) * 8 + pre).to_numpy()
    o = d.outs_post.astype(int).to_numpy()
    s2 = np.where(o >= 3, 24, np.minimum(o, 2) * 8 + post.to_numpy())
    runs = np.minimum(d.runs.astype(int).to_numpy(), 4)
    T = np.zeros((7, 24, 25, 5))
    np.add.at(T, (ev, s, s2, runs), 1)
    T /= np.maximum(T.sum((2, 3), keepdims=True), 1)
    rates = np.bincount(ev, minlength=7) / len(ev)
    return T, rates, int(len(d))


def game_pmf(T, rates, c, max_pa=30, innings=9):
    """Exact run distribution when the odds of every on-base event are multiplied by c."""
    w = rates.copy(); w[2:] *= c; w /= w.sum()
    M = np.tensordot(w, T, axes=1)          # 24 x 25 x 5
    state = np.zeros((24, KMAX + 1)); state[0, 0] = 1.0
    done = np.zeros(KMAX + 1)
    for _ in range(max_pa):
        new = np.zeros((24, KMAX + 1))
        for r in range(5):
            moved = M[:, :, r].T @ state     # 25 x runs
            if r:
                moved = np.concatenate([np.zeros((25, r)), moved[:, :-r]], axis=1)
            new += moved[:24]
            done += moved[24]
        state = new
        if state.sum() < 1e-10:
            break
    inning = done / done.sum()
    out = inning.copy()
    for _ in range(innings - 1):
        out = np.convolve(out, inning)[: KMAX + 1]
    return out / out.sum()


class Markov:
    def __init__(self):
        T, rates, self.n_pa = transitions()
        cs = np.exp(np.linspace(np.log(0.45), np.log(2.2), 90))
        self.pmfs = np.array([game_pmf(T, rates, c) for c in cs])
        self.means = self.pmfs @ np.arange(KMAX + 1)

    def pmf(self, mu):
        mu = np.clip(mu, self.means[0], self.means[-1])
        i = np.clip(np.searchsorted(self.means, mu), 1, len(self.means) - 1)
        w = ((mu - self.means[i - 1]) / (self.means[i] - self.means[i - 1]))[:, None]
        return (1 - w) * self.pmfs[i - 1] + w * self.pmfs[i]


def discrete_scores(pmf, y):
    """CRPS, log score, central-interval coverage and randomised-PIT coverage for integer outcomes."""
    k = np.arange(KMAX + 1)
    y = np.minimum(y.astype(int), KMAX)
    cdf = np.cumsum(pmf, 1)
    out = {"n": int(len(y)), "crps": float(np.mean(((cdf - (k[None, :] >= y[:, None])) ** 2).sum(1))),
           "log_score": float(-np.mean(np.log(np.maximum(pmf[np.arange(len(y)), y], 1e-12))))}
    py = pmf[np.arange(len(y)), y]
    pit = cdf[np.arange(len(y)), y] - np.random.default_rng(SEED).random(len(y)) * py
    for lvl in (0.5, 0.8, 0.95):
        lo = (cdf < (1 - lvl) / 2).sum(1); hi = (cdf < 1 - (1 - lvl) / 2).sum(1)
        out[f"interval_coverage{int(lvl * 100)}"] = float(np.mean((y >= lo) & (y <= hi)))
        out[f"pit_coverage{int(lvl * 100)}"] = float(np.mean(np.abs(pit - 0.5) <= lvl / 2))
    return out


def main():
    d = long_table()
    d = d[d.split != "warmup"].reset_index(drop=True)
    y = d.y.to_numpy(float)
    tr = (d.split == "train").to_numpy()
    mk = Markov()
    k = np.arange(KMAX + 1)

    mu_const = np.exp(d.lg.to_numpy()) * (y[tr].mean() / np.exp(d.lg.to_numpy()[tr]).mean())
    mu, glm = fit_mu(d, FULL, tr)
    variants = {"no_weather": ["temp", "wind"], "no_starter": ["sp"], "no_bullpen": ["bp"], "no_park": ["park"]}
    mus = {n: fit_mu(d, [c for c in FULL if c not in drop], tr)[0] for n, drop in variants.items()}
    r_const, r = fit_r(y[tr], mu_const[tr]), fit_r(y[tr], mu[tr])

    pm = {"league_nb": pmf_nb(mu_const, r_const), "poisson": pmf_poisson(mu), "negbin": pmf_nb(mu, r),
          "markov": mk.pmf(mu)}
    for n, m in mus.items():
        pm[f"negbin_{n}"] = pmf_nb(m, fit_r(y[tr], m[tr]))

    disc = {}
    for split in ("val", "test"):
        m = (d.split == split).to_numpy()
        disc[split] = {n: discrete_scores(p[m], y[m]) for n, p in pm.items()}

    keep = (d.split != "train").to_numpy()
    base = pd.DataFrame({"event_id": d.gid + "-" + d.side, "event_time": d.date, "season": d.season,
                         "split": d.split, "y": y})
    for n, p in pm.items():
        mean = p @ k
        base[f"mu__{n}"] = mean
        base[f"sigma__{n}"] = np.sqrt(p @ (k ** 2) - mean ** 2)
    ds = {"sources": [RETRO_SRC], "attribution": ATTR, "n_train": int(tr.sum()),
          "n_val": int((d.split == "val").sum()), "n_test": int((d.split == "test").sum()),
          "train_period": "2016-2021", "val_period": "2022-2023", "test_period": "2024-2026"}
    coefs = {a: float(b) for a, b in glm.params.items()}
    desc = {"league_nb": "trailing league mean, NegBin", "poisson": "Poisson GLM mean, Poisson spread",
            "negbin": "same mean, NegBin spread", "markov": "same mean, shape from base-out Markov simulation"}
    models = {n: {"description": desc.get(n, "NegBin ablation"), "complexity": "medium" if n == "markov" else "low",
                  "params": {"glm": coefs, "dispersion_r": r} if n in ("poisson", "negbin") else {}} for n in pm}
    common = {"agent": "apex-baseball", "sport": "mlb", "status": "Preliminary",
              "interpretation": "See research/reports/baseball.md. Discrete CRPS/coverage in data/processed/mlb/"
                                "runs_results.json; scorer CRPS uses a Gaussian approximation of each distribution.",
              "weaknesses": "Home and away runs treated as independent; home 9th-inning truncation and extra innings "
                            "not modelled; observed game-time weather; starter assumed announced.",
              "next_action": "Model innings played and joint team scores.",
              "run_command": "uv run python -m labs.baseball.features && uv run python -m labs.baseball.runs"}
    ab = [{"removed": "+".join(c), "model": f"negbin_{n}", "note": "mean-model ablation"} for n, c in variants.items()]
    experiment.save({**common, "id": "MLB-E02", "title": "Team runs: Poisson vs NegBin vs base-out simulation",
                     "hypothesis_ids": ["MLB-H06", "MLB-H07"], "task": "continuous", "dataset": ds,
                     "models": models, "ablations": ab, "baseline": "poisson", "primary": "negbin"},
                    base[keep])

    # E03: total runs over 8.5, assuming independent team scores
    idx = d[keep].reset_index().sort_values(["gid", "side"])
    h, a = idx[idx.side == "h"], idx[idx.side == "a"]
    assert (h.gid.to_numpy() == a.gid.to_numpy()).all()
    tot = h.y.to_numpy() + a.y.to_numpy()
    out = pd.DataFrame({"event_id": h.gid, "event_time": h.date, "season": h.season, "split": h.split,
                        "y": (tot > 8.5).astype(float)})
    for n, p in pm.items():
        ph, pa = p[h["index"].to_numpy()], p[a["index"].to_numpy()]
        cdf_a = np.cumsum(pa, 1)
        under = sum(ph[:, i] * cdf_a[:, 8 - i] for i in range(9))
        out[f"p__{n}"] = np.clip(1 - under, 1e-6, 1 - 1e-6)
    experiment.save({**common, "id": "MLB-E03", "title": "Game total over 8.5 runs from team run distributions",
                     "hypothesis_ids": ["MLB-H06", "MLB-H07"], "task": "binary",
                     "dataset": {**ds, "n_train": ds["n_train"] // 2, "n_val": ds["n_val"] // 2,
                                 "n_test": ds["n_test"] // 2},
                     "models": models, "ablations": ab, "baseline": "poisson", "primary": "negbin"}, out)

    # weather coefficients with game-clustered standard errors, training block and all seasons
    fits = {}
    full = long_table(); full = full[full.season >= 2016].reset_index(drop=True)
    for label, mask in (("train_2016_2021", full.season <= 2021), ("all_2016_2026", full.season >= 2016)):
        X = sm.add_constant(full.loc[mask, FULL].astype(float))
        m = sm.GLM(full.y[mask], X, family=sm.families.Poisson(), offset=full.lg[mask]).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(full.gid[mask])[0]})
        mhat = m.predict(X, offset=full.lg[mask]).to_numpy()
        fits[label] = {"params": m.params.to_dict(), "se": m.bse.to_dict(), "n": int(mask.sum()),
                       "dispersion_r": fit_r(full.y[mask].to_numpy(float), mhat)}
    json.dump({"discrete": disc, "fits": fits, "r_train": r, "markov_train_pa": mk.n_pa,
               "var_over_mean_train": float(np.var(y[tr] - mu[tr]) / mu[tr].mean())},
              open(RESULTS, "w"), indent=1)
    print(json.dumps(disc["test"], indent=1)); print(json.dumps(fits, indent=1)); print("r", r)


if __name__ == "__main__":
    main()
