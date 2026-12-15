"""LIT-B02: Szczecinski (2022) G-Elo margin-of-victory rating, Premier League part.
run: uv run python -m labs.replication.b.gelo
"""
import numpy as np
import pandas as pd

from apex import RAW
from labs.replication.b.common import boot_diff, dump, save

SRC = ["football-data.co.uk Premier League E0 files (data/raw/soccer/footballdata)"]
TRAIN, VAL, TEST = range(9, 14), range(14, 19), range(19, 26)


def load():
    frames = []
    for a in range(9, 26):
        d = pd.read_csv(RAW / "soccer" / "footballdata" / f"E0_{a:02d}{a+1:02d}.csv", encoding="latin-1")
        d = d.dropna(subset=["HomeTeam", "FTHG"])
        d["date"] = pd.to_datetime(d.Date, dayfirst=True, format="mixed")
        d["season"] = a
        frames.append(d[["season", "date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].sort_values("date", kind="stable"))
    return pd.concat(frames, ignore_index=True)


def categories(gd, deltas):
    """Ordinal category of the goal difference; deltas=() gives away/draw/home."""
    k = len(deltas)
    mag = sum((np.abs(gd) > t).astype(int) for t in deltas) if k else 0
    return np.where(gd == 0, k + 1, np.where(gd > 0, k + 2 + mag, k - mag)).astype(int)


def coefficients(cat, J):
    """Closed-form estimates, eqs. (43)-(46)."""
    f = np.bincount(cat, minlength=J + 1) / len(cat)
    eta = .5 * np.log10(f[J] / f[0])
    xi = np.sqrt(f[0] * f[J])
    alpha = .5 * np.log10(f * f[::-1]) - np.log10(xi)
    delta = np.log10(f / f[::-1]) / (2 * eta)
    return alpha, delta, eta, f


def run(d, cat, alpha, delta, eta, K):
    J = len(alpha) - 1
    s = (delta + 1) / 2
    P = np.empty((len(d), J + 1))
    r, cur = {}, None
    for i, (season, h, a, c) in enumerate(zip(d.season, d.HomeTeam, d.AwayTeam, cat)):
        if season != cur:
            r, cur = {}, season
        z = r.get(h, 0.0) - r.get(a, 0.0) + eta
        p = 10.0 ** (alpha + delta * z)
        P[i] = p / p.sum()
        step = K * (s[c] - s @ P[i])
        r[h] = r.get(h, 0.0) + step
        r[a] = r.get(a, 0.0) - step
    m = J // 2
    return np.column_stack([P[:, :m].sum(1), P[:, m], P[:, m + 1:].sum(1)])  # away, draw, home


def metrics(P3, y):
    o = np.eye(3)[y]
    return {"LS": -np.log(P3[np.arange(len(y)), y]),
            "RPS": .5 * ((np.cumsum(P3, 1) - np.cumsum(o, 1))[:, :2] ** 2).sum(1),
            "AC": (P3.argmax(1) == y).astype(float)}


def main():
    d = load()
    gd = (d.FTHG - d.FTAG).to_numpy()
    y = categories(gd, ())
    second_half = d.groupby("season").cumcount() >= 190
    mask = {k: (d.season.isin(v) & second_half).to_numpy() for k, v in
            {"train": TRAIN, "val": VAL, "test": TEST}.items()}
    tr_all = d.season.isin(TRAIN).to_numpy()
    specs = {"elo_davidson": (), "gelo_d1": (1,), "gelo_d2": (2,), "gelo_d3": (3,), "gelo_d1d2": (1, 2)}
    res, P = {"coefficients": {}}, {}
    for name, dl in specs.items():
        cat = categories(gd, dl)
        J = 2 * len(dl) + 2
        alpha, delta, eta, f = coefficients(cat[tr_all], J)
        grid = np.arange(.01, .41, .005)
        ls = [metrics(run(d, cat, alpha, delta, eta, k), y)["LS"][mask["train"]].mean() for k in grid]
        K = float(grid[int(np.argmin(ls))])
        res["coefficients"][name] = {"f": f, "alpha": alpha[1:J // 2 + 1].tolist(),
                                     "delta_tilde": ((delta + 1) / 2)[1:J // 2].tolist(), "eta": eta, "K": K,
                                     "train_LS": min(ls)}
        res["coefficients"][name]["f"] = f.tolist()
        P[name] = run(d, cat, alpha, delta, eta, K)
    freq = np.bincount(y[tr_all], minlength=3) / tr_all.sum()
    P["frequencies"] = np.tile(freq, (len(d), 1))
    for split in ("val", "test"):
        m = mask[split]
        res[split] = {"n": int(m.sum())}
        for name, p in P.items():
            res[split][name] = {k: float(v[m].mean()) for k, v in metrics(p, y).items()}
        wk = (d.season.astype(str) + "-" + d.date.dt.isocalendar().week.astype(str))[m]
        for name in [n for n in specs if n != "elo_davidson"]:
            res[split][name + "_minus_davidson_LS"] = boot_diff(
                metrics(P[name], y)["LS"][m], metrics(P["elo_davidson"], y)["LS"][m], wk)
    best = min([n for n in specs if n != "elo_davidson"], key=lambda n: res["coefficients"][n]["train_LS"])
    res["selected_on_train"] = best
    dump("gelo", res)

    keep = mask["val"] | mask["test"]
    for_save = d[keep]
    # experiment contract is binary/continuous: store the home-win probability (3-outcome scores are in results/)
    preds = pd.DataFrame({"event_id": [f"epl-{r.season}-{r.HomeTeam}-{r.AwayTeam}" for r in for_save.itertuples()],
                          "event_time": for_save.date, "season": 2000 + for_save.season,
                          "split": np.where(for_save.season.isin(VAL), "val", "test"),
                          "y": (for_save.FTHG > for_save.FTAG).astype(int)})
    for name, p in P.items():
        preds["p__" + name] = p[keep, 2]
    save("REP-E25", preds, sport="soccer", task="binary", module="gelo",
         title="Replication of G-Elo (Szczecinski 2022) on the Premier League: home-win probability",
         models={n: (n, res["coefficients"].get(n, {}), 2) for n in P},
         baseline="elo_davidson", primary=best, sources=SRC, train=(int(tr_all.sum()), "2009/10-2013/14"),
         status="Preliminary",
         interpretation="Three-outcome log loss (pre-registered) is in labs/replication/b/results/gelo.json; "
                        "this record scores only the home-win probability. See research/replications/LIT-B02.md.",
         weaknesses="Saved metric is binary home win, a change from the pre-registered 3-outcome log loss forced by "
                    "the experiment contract. Ratings reset each season as in the paper (weak baseline for practice).")


if __name__ == "__main__":
    main()
