"""Tuned team-level win baselines: log5 on shrunk win percentage and Pythagorean (tuned exponent) log5, both with a home edge.
Tuned on validation 2022-23 (grid below); information = results before the game only (no starters)."""
import itertools

import numpy as np
import pandas as pd

from apex import metrics as M
from labs.baseball.common import gameinfo
from labs.baseball.phase3 import corrected

GRID = {"k": (25, 50, 100, 200, 400), "prior_w": (0.3, 0.5, 0.7, 0.9), "x": (1.5, 1.7, 1.83, 2.0, 2.2), "hfa": (0.0, 0.05, 0.10, 0.15, 0.20)}


def history():
    g = gameinfo()
    bad = set(corrected.suspended().gid)
    g = g[~g.gid.isin(bad) & (g.vruns != g.hruns)].sort_values(["date", "number", "gid"]).reset_index(drop=True)
    cur, prior, rows, season = {}, {}, [], None
    for r in g.itertuples():
        if r.season != season:
            prior = {t: (v["w"] / max(v["g"], 1), v["rs"], v["ra"], v["g"]) for t, v in cur.items()}
            cur, season = {}, r.season
        f = []
        for t in (r.hometeam, r.visteam):
            c = cur.get(t, {"w": 0, "g": 0, "rs": 0, "ra": 0})
            p = prior.get(t, (0.5, 700.0, 700.0, 162))
            f += [c["w"], c["g"], c["rs"], c["ra"], p[0], p[1], p[2], p[3]]
        rows.append(f)
        for t, rs, ra in ((r.hometeam, r.hruns, r.vruns), (r.visteam, r.vruns, r.hruns)):
            c = cur.setdefault(t, {"w": 0, "g": 0, "rs": 0, "ra": 0})
            c["w"] += rs > ra
            c["g"] += 1
            c["rs"] += rs
            c["ra"] += ra
    cols = [f"{s}_{n}" for s in ("h", "a") for n in ("w", "g", "rs", "ra", "pw", "prs", "pra", "pg")]
    f = pd.DataFrame(rows, columns=cols)
    f.insert(0, "gid", g.gid)
    f["y"] = (g.hruns > g.vruns).astype(float).to_numpy()
    f["season"] = g.season.to_numpy()
    return f


def pct(f, s, k, pw, x, pyth):
    w, gms, rs, ra = f[f"{s}_w"], f[f"{s}_g"], f[f"{s}_rs"], f[f"{s}_ra"]
    pyp = lambda a, b: a ** x / (a ** x + b ** x)
    prior_pct = 0.5 + pw * (np.where(pyth, pyp(f[f"{s}_prs"], f[f"{s}_pra"]), f[f"{s}_pw"]) - 0.5)
    cur = np.where(pyth, np.where(gms > 0, pyp(rs + 1, ra + 1), 0.5), w / np.maximum(gms, 1))
    return (gms * cur + k * prior_pct) / (gms + k)


def predict(f, k, pw, x, hfa, pyth):
    ph, pa = pct(f, "h", k, pw, x, pyth), pct(f, "a", k, pw, x, pyth)
    l5 = ph * (1 - pa) / (ph * (1 - pa) + pa * (1 - ph))
    z = np.log(l5 / (1 - l5)) + hfa
    return np.clip(1 / (1 + np.exp(-z)), 0.01, 0.99)


def tune(f, val_mask):
    out, ntried = {}, 0
    for name, pyth in (("log5", False), ("pythag", True)):
        best = None
        for k, pw, x, hfa in itertools.product(GRID["k"], GRID["prior_w"], GRID["x"] if pyth else (2.0,), GRID["hfa"]):
            ntried += 1
            ll = M.log_loss(f.y.to_numpy()[val_mask], predict(f[val_mask], k, pw, x, hfa, pyth))
            if best is None or ll < best[0]:
                best = (ll, dict(k=k, pw=pw, x=x, hfa=hfa))
        out[name] = {"params": best[1], "val_ll": best[0], "pyth": pyth}
    return out, ntried
