"""LIT-B01: Miller (2006) Weibull derivation of the Pythagorean formula; forecasting extension 2005-2025.
run: uv run python -m labs.replication.b.pythag
"""
import csv
import io
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize, minimize_scalar

from apex import RAW
from apex.data import fetch
from labs.replication.b.common import boot_diff, dump, save
from labs.replication.b.download import RS

SRC = ["Retrosheet game logs (see Retrosheet notice in data/manifests/mlb.jsonl)"]
AL2004 = ["BOS", "NYA", "BAL", "TBA", "TOR", "MIN", "CHA", "CLE", "DET", "KCA", "ANA", "OAK", "TEX", "SEA"]
EDGES = np.array([-.5, .5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 11.5, np.inf])


def games(y):
    f = fetch(f"https://www.retrosheet.org/gamelogs/gl{y}.zip", f"retrosheet_gl/gl{y}.zip", "mlb",
              "Retrosheet game logs", RS)
    z = zipfile.ZipFile(f)
    rows = []
    for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1")):
        date, num, vis, home, vr, hr = r[0], r[1], r[3], r[6], int(r[9]), int(r[10])
        rows.append((date, num, vis, vr, hr))
        rows.append((date, num, home, hr, vr))
    return pd.DataFrame(rows, columns=["date", "num", "team", "rs", "ra"]).sort_values(["date", "num"])


def area(alpha, gamma):
    cdf = 1 - np.exp(-((np.clip(EDGES + .5, 0, None)) / alpha) ** gamma)
    cdf[-1] = 1
    return np.diff(cdf)


def fit_team(rs, ra, how):
    hs, ha = np.histogram(rs, EDGES)[0], np.histogram(ra, EDGES)[0]
    n = len(rs)
    x0 = [rs.mean() * 1.13, ra.mean() * 1.13, 1.8]
    if how == "ls":
        r = least_squares(lambda t: np.r_[hs - n * area(t[0], t[2]), ha - n * area(t[1], t[2])], x0,
                          bounds=([1, 1, .5], [15, 15, 4]))
        return r.x
    nll = lambda t: -(hs @ np.log(area(t[0], t[2]) + 1e-300) + ha @ np.log(area(t[1], t[2]) + 1e-300))
    return minimize(nll, x0, bounds=[(1, 15), (1, 15), (.5, 4)], method="L-BFGS-B").x


def chi_fit(rs, ra, t):
    n = len(rs)
    out = 0
    for x, a in [(rs, t[0]), (ra, t[1])]:
        e = n * area(a, t[2])
        out += np.sum((np.histogram(x, EDGES)[0] - e) ** 2 / e)
    return out


def chi_indep(rs, ra):
    o = np.zeros((12, 12))
    for a, b in zip(np.minimum(rs, 11), np.minimum(ra, 11)):
        o[a, b] += 1
    o[11, 11] = 0  # structural zero, as in the paper
    e = 1 - np.eye(12)
    for i in range(200):
        e *= (o.sum(1) / e.sum(1))[:, None]
        e *= o.sum(0) / e.sum(0)
    m = (e > 0) & ~np.eye(12, dtype=bool)
    return np.sum((o[m] - e[m]) ** 2 / e[m])


def py(rs, ra, g):
    return rs ** g / (rs ** g + ra ** g)


def season_table(y):
    d = games(y)
    rows = []
    for team, t in d.groupby("team"):
        w = (t.rs > t.ra).to_numpy()
        h = len(t) // 2
        a, b = t.iloc[:h], t.iloc[h:]
        rows.append({"season": y, "team": team, "g1": h, "w1": w[:h].mean(), "y": w[h:].mean(), "wpct": w.mean(),
                     "rs": t.rs.sum(), "ra": t.ra.sum(), "rs1": a.rs.sum(), "ra1": a.ra.sum(),
                     "g_ml": fit_team(t.rs.to_numpy(), t.ra.to_numpy(), "ml")[2], "n": len(t)})
    return pd.DataFrame(rows)


def main():
    res = {}
    d = games(2004)
    rows = []
    for tm in AL2004:
        t = d[d.team == tm]
        rs, ra = t.rs.to_numpy(), t.ra.to_numpy()
        row = {"team": tm, "games": len(t), "obs_wins": int((rs > ra).sum())}
        for how in ("ls", "ml"):
            f = fit_team(rs, ra, how)
            mean = lambda a: a * __import__("math").gamma(1 + 1 / f[2]) - .5
            row[f"gamma_{how}"] = f[2]
            row[f"pred_wins_{how}"] = len(t) * py(mean(f[0]) + .5, mean(f[1]) + .5, f[2])
            if how == "ml":
                row["chi2_fit_20df"] = chi_fit(rs, ra, f)
        row["chi2_indep_109df"] = chi_indep(rs, ra)
        rows.append(row)
    t = pd.DataFrame(rows)
    res["al2004_teams"] = t.round(3).to_dict("records")
    for how in ("ls", "ml"):
        diff = t.obs_wins - t[f"pred_wins_{how}"]
        res[f"al2004_{how}"] = {"gamma_mean": t[f"gamma_{how}"].mean(), "gamma_sd": t[f"gamma_{how}"].std(),
                                "gamma_median": t[f"gamma_{how}"].median(), "mean_diff_wins": diff.mean(),
                                "sd_diff": diff.std(), "mean_abs_diff": diff.abs().mean()}

    tab = pd.concat([season_table(y) for y in list(range(2000, 2020)) + list(range(2021, 2026))],
                    ignore_index=True)

    def gamma_obs(f):
        return minimize_scalar(lambda g: np.sum((f.wpct - py(f.rs, f.ra, g)) ** 2), bounds=(1, 3),
                               method="bounded").x

    for lab, f in [("2004", tab[tab.season == 2004]), ("2005-2019", tab[tab.season.between(2005, 2019)]),
                   ("2021-2025", tab[tab.season >= 2021])]:
        res[f"gamma_{lab}"] = {"weibull_ml_team_mean": f.g_ml.mean(), "weibull_ml_team_sd": f.g_ml.std(),
                               "best_fit_to_wpct": gamma_obs(f),
                               "rmse_wins_162_g1.82": float(162 * np.sqrt(np.mean((f.wpct - py(f.rs, f.ra, 1.82)) ** 2)))}

    # forecasting extension: second-half win pct from first half. Shrinkage k and gamma tuned on 2000-2004.
    tune = tab[tab.season <= 2004]
    shrunk = lambda p, n, k: (p * n + .5 * k) / (n + k)
    ks = np.arange(0, 301, 2)
    k_w = ks[np.argmin([np.mean((tune.y - shrunk(tune.w1, tune.g1, k)) ** 2) for k in ks])]
    k_p = ks[np.argmin([np.mean((tune.y - shrunk(py(tune.rs1, tune.ra1, 1.82), tune.g1, k)) ** 2) for k in ks])]
    tab["mu__wpct"] = tab.w1
    tab["mu__pythag"] = py(tab.rs1, tab.ra1, 1.82)
    tab["mu__wpct_shrunk"] = shrunk(tab.w1, tab.g1, k_w)
    tab["mu__pythag_shrunk"] = shrunk(tab.mu__pythag, tab.g1, k_p)
    tune = tab[tab.season <= 2004]
    res["shrink_k"] = {"wpct": int(k_w), "pythag": int(k_p)}
    for lab, f in [("2000-2004_tune", tune), ("2005-2019", tab[tab.season.between(2005, 2019)]),
                   ("2021-2025", tab[tab.season >= 2021]), ("2005-2025", tab[tab.season >= 2005])]:
        mse = {c[4:]: float(((f.y - f[c]) ** 2).mean()) for c in f if c.startswith("mu__")}
        cl = f.season.astype(str) + f.team
        res[f"forecast_{lab}"] = {"n": len(f), "mse": mse,
                                  "pythag_minus_wpct": boot_diff((f.y - f.mu__pythag) ** 2, (f.y - f.mu__wpct) ** 2, cl),
                                  "shrunk_pythag_minus_shrunk_wpct": boot_diff(
                                      (f.y - f.mu__pythag_shrunk) ** 2, (f.y - f.mu__wpct_shrunk) ** 2, cl)}
    dump("pythag", res)

    p = tab.copy()
    p["split"] = np.where(p.season <= 2004, "val", "test")
    p["event_id"] = p.season.astype(str) + "-" + p.team
    p["event_time"] = pd.to_datetime(p.season.astype(str) + "-07-01")
    p = p[["event_id", "event_time", "season", "split", "y"] + [c for c in p if c.startswith("mu__")]]
    save("REP-E21", p, sport="mlb", task="continuous", module="pythag",
         title="Pythagorean expectation (Miller 2006) as a second-half forecaster",
         models={"wpct": ("first-half win pct", {}, 0), "pythag": ("Pythagorean 1.82 on first-half runs", {}, 0),
                 "wpct_shrunk": ("win pct shrunk to .500", {"k": int(k_w)}, 1),
                 "pythag_shrunk": ("Pythagorean shrunk to .500", {"k": int(k_p)}, 1)},
         baseline="wpct", primary="pythag", sources=SRC, train=(int(len(tune)), "2000-2004"),
         status="Inconclusive",
         interpretation="See research/replications/LIT-B01.md and labs/replication/b/results/pythag.json.",
         weaknesses="Team-season level, 30 teams per season; schedule strength and roster changes ignored; the paper "
                    "itself is a derivation and fit, not a forecasting claim; 2020 omitted.")


if __name__ == "__main__":
    main()
