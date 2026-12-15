"""REP-E07 (LIT-008 Ranjan & Gneiting): the paper's simulation and the beta-transformed linear pool on NBA forecasts."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.stats import beta, norm
from apex import SEED, experiment
from labs.replication.a.common import *
from labs.replication.a.sched import RES

clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
ll = lambda y, p: -(y * np.log(clip(p)) + (1 - y) * np.log(1 - clip(p)))


def fit_pool(P, y, kind):
    """kind: olp (weights), blp (alpha=beta>=1), blp2 (free alpha, beta). Returns predictor and parameters."""
    k = P.shape[1]

    def unpack(t):
        w = softmax(np.r_[t[:k - 1], 0.0])
        if kind == "olp":
            return w, 1.0, 1.0
        if kind == "blp":
            return w, t[k - 1], t[k - 1]
        return w, t[k - 1], t[k]

    def f(t):
        w, a, b = unpack(t)
        return ll(y, beta.cdf(P @ w, a, b)).mean()

    x0 = np.r_[np.zeros(k - 1), {"olp": [], "blp": [1.2], "blp2": [1.2, 1.2]}[kind]]
    bounds = [(-6, 6)] * (k - 1) + {"olp": [], "blp": [(1.0, 20)], "blp2": [(0.1, 20)] * 2}[kind]
    r = minimize(f, x0, method="L-BFGS-B", bounds=bounds)
    w, a, b = unpack(r.x)
    return (lambda Q: beta.cdf(Q @ w, a, b)), {"w": w.tolist(), "alpha": float(a), "beta": float(b)}


def reliability(y, p, bins=20):
    b = np.minimum((p * bins).astype(int), bins - 1)
    n, o, f = np.bincount(b, minlength=bins), np.bincount(b, y, bins), np.bincount(b, p, bins)
    m = n > 0
    q, fm = o[m] / n[m], f[m] / n[m]
    return {"BS": float(np.mean((p - y) ** 2)), "REL": float(np.sum(n[m] * (fm - q) ** 2) / len(y)),
            "RES": float(np.sum(n[m] * (q - y.mean()) ** 2) / len(y)), "UNC": float(y.mean() * (1 - y.mean()))}


def simulation():
    rng = np.random.default_rng(SEED)

    def draw(n=10000):
        a1, a2 = rng.normal(0, 1, n), rng.normal(0, np.sqrt(2), n)
        y = (rng.random(n) < norm.cdf(a1 + a2)).astype(float)
        return np.column_stack([norm.cdf(a1 / np.sqrt(3)), norm.cdf(a2 / np.sqrt(2))]), y

    (P, y), (Q, z) = draw(), draw()
    olp, po = fit_pool(P, y, "olp")
    blp, pb = fit_pool(P, y, "blp")
    preds = {"p1": Q[:, 0], "p2": Q[:, 1], "ELP": Q.mean(1), "OLP": olp(Q), "BLP": blp(Q),
             "CP": norm.cdf(np.sqrt(3) * norm.ppf(Q[:, 0]) + np.sqrt(2) * norm.ppf(Q[:, 1]))}
    paper = {"p1": .2113, "p2": .1685, "ELP": .1590, "OLP": .1563, "BLP": .1199, "CP": .1186}
    return {"olp": po, "blp": pb, "paper_olp": [0.246, 0.754], "paper_blp": [0.519, 0.481, 9.55],
            "scores": {k: {**reliability(z, v), "paper_BS": paper[k]} for k, v in preds.items()}}


def elo(g, k, hca, carry):
    r, last = {}, {}
    p = np.empty(len(g))
    for i, row in enumerate(g.itertuples()):
        for t in (row.home_id, row.away_id):
            if t not in r:
                r[t] = 1500.0
            elif last[t] != row.season:
                r[t] = 1500 + carry * (r[t] - 1500)
            last[t] = row.season
        d = r[row.home_id] - r[row.away_id] + (0 if row.neutral else hca)
        p[i] = 1 / (1 + 10 ** (-d / 400))
        win = row.margin > 0
        mult = (abs(row.margin) + 3) ** 0.8 / (7.5 + 0.006 * (d if win else -d))
        u = k * mult * (win - p[i])
        r[row.home_id] += u
        r[row.away_id] -= u
    return p


def main():
    res = {"simulation": simulation()}
    g = nba_games().reset_index(drop=True)
    g["home_court"] = (~g.neutral).astype(float)
    y = (g.margin > 0).to_numpy(float)
    VAL, TEST = range(2019, 2023), range(2023, 2027)
    val = g.season.isin(VAL).to_numpy()
    best = min((ll(y[val], elo(g, k, h, c)[val]).mean(), k, h, c)
               for k in (8, 14, 20) for h in (40, 60, 80, 100) for c in (0.5, 0.65, 0.8))
    p_elo = elo(g, *best[1:])
    params, _ = tune_decay(g, VAL)
    m0 = decay_ridge(g, *params, range(2005, 2027))
    p_dec = np.full(len(g), np.nan)
    season = g.season.to_numpy()
    for s in range(2008, 2027):
        tr = (season >= 2005) & (season < s)
        sd = np.std(g.margin.to_numpy()[tr] - m0[tr])
        p_dec[season == s] = norm.cdf(m0[season == s] / sd)
    P = np.column_stack([p_elo, p_dec])
    out = {n: np.full(len(g), np.nan) for n in ("elo", "decay", "elp", "olp", "blp", "blp2")}
    pars = {}
    for s in list(VAL) + list(TEST):
        tr = (season >= 2008) & (season < s)
        te = season == s
        out["elo"][te], out["decay"][te], out["elp"][te] = P[te, 0], P[te, 1], P[te].mean(1)
        for kind in ("olp", "blp", "blp2"):
            fn, par = fit_pool(P[tr], y[tr], kind)
            out[kind][te] = fn(P[te])
            pars[f"{s} {kind}"] = par
    keep = g.season.isin(list(VAL) + list(TEST)).to_numpy()
    d = g[keep]
    pred = pd.DataFrame({"event_id": d.game_id.astype(str), "event_time": d.day, "season": d.season,
                         "split": np.where(d.season.isin(list(VAL)), "val", "test"), "y": y[keep].astype(int)})
    for n, v in out.items():
        pred[f"p__{n}"] = clip(v[keep])
    single = min(("elo", "decay"), key=lambda n: ll(pred.y, pred[f"p__{n}"])[pred.split == "val"].mean())
    res.update({"elo_params_k_hca_carry": best[1:], "decay_params": params, "best_single": single,
                "pool_params_2026": {k: v for k, v in pars.items() if k.startswith("2026")}})
    for sp in ("val", "test"):
        q = pred[pred.split == sp]
        yy = q.y.to_numpy(float)
        res[sp] = {n: {"logloss": float(ll(yy, q[f"p__{n}"]).mean()), **reliability(yy, q[f"p__{n}"].to_numpy(), 10)} for n in out}
        res[f"blp_minus_{single}_{sp}"] = boot_diff(ll(q.y, q.p__blp), ll(q.y, q[f"p__{single}"]), q.event_time)
        res[f"blp_minus_olp_{sp}"] = boot_diff(ll(q.y, q.p__blp), ll(q.y, q.p__olp), q.event_time)
    d_, ci = res[f"blp_minus_{single}_test"]
    status = "Preliminary" if (d_ <= -0.002 and ci[1] < 0) else ("Inconclusive" if ci[0] < 0 else "Rejected")
    experiment.save(base_meta(
        "REP-E07", "Beta-transformed linear pool of two NBA win-probability sources", ["REP-H07"], "binary",
        ["sportsdataverse-data espn_nba_schedules (CC-BY-4.0)"], pred, single, "blp",
        {n: {"description": t, "params": "", "complexity": c} for n, t, c in (
            ("elo", "margin Elo", 3), ("decay", "decay ridge margin, normal CDF", 4), ("elp", "equal-weight linear pool", 7),
            ("olp", "optimal linear pool", 8), ("blp", "beta-transformed pool, alpha=beta>=1", 9), ("blp2", "beta pool, free alpha/beta", 10))},
        status, f"BLP minus best single ({single}) test log loss {d_:+.5f} (95% CI {ci[0]:+.5f} to {ci[1]:+.5f}); "
        f"BLP minus OLP {res['blp_minus_olp_test'][0]:+.5f}. Pre-registered minimum -0.002.",
        ["The two sources are built from the same results, so they carry little independent information.",
         "Test seasons were already seen by Phase I labs."],
        "Pool only forecasts with distinct information.", "combine"), pred)
    (RES / "combine.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
