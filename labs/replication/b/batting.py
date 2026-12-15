"""LIT-016: Brown (2008) in-season batting average prediction, 2005 and 2015-2025.
run: uv run python -m labs.replication.b.batting
"""
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from apex import RAW
from labs.replication.b.common import boot_diff, dump, save

SRC = ["Retrosheet season CSVs (batting, allplayers); see Retrosheet notice in data/manifests/mlb.jsonl"]


def season(y):
    z = zipfile.ZipFile(RAW / "mlb" / "retrosheet" / f"{y}csvs.zip")
    b = pd.read_csv(z.open(f"{y}batting.csv"), low_memory=False,
                    usecols=["id", "date", "stattype", "gametype", "b_ab", "b_h"])
    b = b[(b.stattype == "value") & (b.gametype == "regular")].copy()
    b["half"] = np.where((b.date // 100 % 100) <= 6, 1, 2)
    g = b.groupby(["id", "half"])[["b_ab", "b_h"]].sum().unstack(fill_value=0)
    d = pd.DataFrame({"N1": g[("b_ab", 1)], "H1": g[("b_h", 1)], "N2": g[("b_ab", 2)], "H2": g[("b_h", 2)]})
    p = pd.read_csv(z.open(f"{y}allplayers.csv")).groupby("id")[["g", "g_p"]].sum()
    d["pitcher"] = (p.g_p > p.g / 2).reindex(d.index).fillna(False).astype(bool)
    return d


def xform(h, n):
    return np.arcsin(np.sqrt((h + .25) / (n + .5)))


def estimators(X, v, h_bw):
    """X: transformed first-half values, v = 1/(4 N1)."""
    out = {"naive": X.copy(), "mean": np.full_like(X, X.mean())}
    wmu = lambda t2: np.sum(X / (t2 + v)) / np.sum(1 / (t2 + v))
    P = len(X)
    # method of moments, iterated (eq. 4.6)
    mu = X.mean()
    for _ in range(200):
        t2 = max(np.sum((X - mu) ** 2 - (P - 1) / P * v), 0) / (P - 1)
        mu = wmu(t2)
    out["eb_mm"] = mu + t2 / (t2 + v) * (X - mu)
    nll = lambda t2: .5 * np.sum(np.log(t2 + v) + (X - wmu(t2)) ** 2 / (t2 + v))
    t2m = minimize_scalar(nll, bounds=(0, .1), method="bounded", options={"xatol": 1e-10}).x
    out["eb_ml"] = wmu(t2m) + t2m / (t2m + v) * (X - wmu(t2m))
    # nonparametric EB (eq. 4.13-4.14)
    np_est = np.empty(P)
    for i in range(P):
        use = (1 + h_bw) * v[i] - v > 0
        s = np.sqrt((1 + h_bw) * np.maximum(v[use], v[i]) - v[use])
        z = (X[i] - X[use]) / s
        dens = np.exp(-.5 * z ** 2) / s
        np_est[i] = X[i] + v[i] * np.sum(-z / s * dens) / np.sum(dens)
    out["npeb"] = np_est
    # harmonic-prior Bayes: flat prior on mu and tau2 (eq. 4.16), grid integration
    t2g = np.linspace(0, .02, 801)
    mus = np.linspace(X.mean() - .1, X.mean() + .1, 401)
    logpost = np.empty((len(t2g), len(mus)))
    for k, t2 in enumerate(t2g):
        w = 1 / (t2 + v)
        logpost[k] = .5 * np.log(w).sum() - .5 * (w.sum() * mus ** 2 - 2 * (w @ X) * mus + w @ X ** 2)
    post = np.exp(logpost - logpost.max())
    post /= post.sum()
    hb = np.empty(P)
    for i in range(P):
        sh = t2g / (t2g + v[i])
        hb[i] = np.sum(post * (mus[None, :] + sh[:, None] * (X[i] - mus[None, :])))
    out["harmonic"] = hb
    mu_js = np.sum(X / v) / np.sum(1 / v)
    shrink = max(1 - (P - 3) / np.sum((X - mu_js) ** 2 / v), 0)
    out["james_stein"] = mu_js + shrink * (X - mu_js)
    return out


def evaluate(d, subset, h_bw=.25):
    s = d if subset == "all" else d[d.pitcher == (subset == "pitchers")]
    s1 = s[s.N1 >= 11]
    X, v = xform(s1.H1, s1.N1).to_numpy(), (1 / (4 * s1.N1)).to_numpy()
    est = estimators(X, v, h_bw)
    val = (s1.N2 >= 11).to_numpy()
    n1, n2 = s1.N1.to_numpy()[val], s1.N2.to_numpy()[val]
    x2 = xform(s1.H2[val], s1.N2[val]).to_numpy()
    r1, r2 = (s1.H1 / s1.N1).to_numpy()[val], (s1.H2[val] / s1.N2[val]).to_numpy()
    res = {"P_est": len(s1), "P_val": int(val.sum())}
    base = {}
    for name, e in est.items():
        ev = e[val]
        rhat = r1 if name == "naive" else np.sin(ev) ** 2
        m = {"tse": np.sum((x2 - ev) ** 2) - np.sum(1 / (4 * n2)),
             "tse_r": np.sum((r2 - rhat) ** 2) - np.sum(r2 * (1 - r2) / n2),
             "twse": np.sum(n1 * (x2 - ev) ** 2) - np.sum(n1 / (4 * n2)),
             "mse_avg": np.mean((r2 - rhat) ** 2)}
        base = base or dict(m)
        res[name] = {"TSE*": m["tse"] / base["tse"], "TSE*_R": m["tse_r"] / base["tse_r"],
                     "TWSE*": m["twse"] / base["twse"], "mse_avg": m["mse_avg"]}
    preds = pd.DataFrame({"id": s1.index[val], "y": r2})
    for name, e in est.items():
        preds["mu__" + name] = r1 if name == "naive" else np.sin(e[val]) ** 2
    return res, preds


def main():
    years = [2005, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]
    res, frames = {}, []
    for y in years:
        d = season(y)
        res[y] = {k: evaluate(d, k, .30 if k == "pitchers" else .25)[0]
                  for k in ("all", "nonpitchers", "pitchers") if (d[d.pitcher].N1 >= 11).sum() > 20 or k != "pitchers"}
        if y == 2005:
            res["2005_means"] = {g: {f"half{h}": float((x[f"H{h}"] / x[f"N{h}"])[x[f"N{h}"] >= 11].mean())
                                     for h in (1, 2)}
                                 for g, x in [("nonpitchers", d[~d.pitcher]), ("pitchers", d[d.pitcher]), ("all", d)]}
        p = evaluate(d, "all")[1]
        p["season"] = y
        frames.append(p)
    p = pd.concat(frames, ignore_index=True)
    p["split"] = np.where(p.season == 2005, "val", "test")
    p["event_id"] = p.season.astype(str) + "-" + p.id
    p["event_time"] = pd.to_datetime(p.season.astype(str) + "-07-01")
    t = p[p.split == "test"]
    for c in ["james_stein", "eb_mm", "npeb"]:
        res[f"test_mse_{c}_minus_naive"] = boot_diff((t.y - t[f"mu__{c}"]) ** 2, (t.y - t.mu__naive) ** 2, t.id)
        res[f"test_mse_{c}_minus_mean"] = boot_diff((t.y - t[f"mu__{c}"]) ** 2, (t.y - t.mu__mean) ** 2, t.id)
    res["test_mse"] = {c[4:]: float(((t.y - t[c]) ** 2).mean()) for c in t if c.startswith("mu__")}
    dump("batting", res)
    save("REP-E20", p.drop(columns="id"), sport="mlb", task="continuous", module="batting",
         title="Replication of Brown (2008): second-half batting average from first half",
         models={"naive": ("first-half average", {}, 0), "mean": ("league mean of first-half values", {}, 0),
                 "eb_mm": ("parametric EB, moments", {}, 2), "eb_ml": ("parametric EB, ML", {}, 2),
                 "npeb": ("Brown-Greenshtein nonparametric EB", {"h": .25}, 2),
                 "harmonic": ("hierarchical Bayes, flat hyperprior", {}, 2),
                 "james_stein": ("positive-part James-Stein", {}, 1)},
         baseline="naive", primary="james_stein", sources=SRC, train=(0, "within-season first half only"),
         status="Preliminary",
         interpretation="Shrinkage beats the naive first-half average in 2005 and in every later season pooled. "
                        "See research/replications/LIT-016.md.",
         weaknesses="Each season is fitted on its own first half; no prior-season information (by the paper's design). "
                    "Conditional on >=11 at-bats in both halves. Pitchers largely stop batting after 2021 (universal DH).")


if __name__ == "__main__":
    main()
