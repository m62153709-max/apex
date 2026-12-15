"""Equal-effort tuned QB-aware Elo baseline (margin-of-victory multiplier, draft-prior QB value, adaptive HFA) with
a wide grid (Phase II grids hit their edges).  Reuses the Phase II Elo engine; only the grid and protocol change.
Tuning objective: win log loss on [first, end] seasons (default 2008..end).  Random search + coordinate descent."""
import json
import sys

import numpy as np

from apex import SEED, metrics as M
from labs.football.phase2 import common as C
from labs.football.phase2.games import Elo, prob

from . import data as D

GRID = {"k": [4, 6, 8, 10, 12, 14, 18, 22, 28, 36, 48, 64], "hfa": [0, 10, 20, 30, 40, 50, 60, 75, 90, 110],
        "carry": [0.2, 0.3, 0.4, 0.5, 0.6, 0.67, 0.75, 0.85, 0.92, 1.0],
        "c": [0, 100, 250, 400, 500, 650, 800, 1000, 1300, 1700, 2200],
        "clev": [0, 50, 100, 200, 300, 400, 550, 750, 1000, 1400],
        "beta": [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0], "qb_hl": [6, 10, 16, 24, 32, 48, 80, 130, 200],
        "qb_k": [25, 60, 100, 175, 250, 400, 600, 900, 1500], "qb_prior": [-0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0, 0.1],
        "draft": [0.0, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25], "rest": [0, 1.5, 3, 5, 8, 12, 18],
        "hfa_lr": [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0], "playoff": [0.7, 0.85, 1.0, 1.1, 1.2, 1.3, 1.5], "mov": [True]}
START = {"k": 14, "hfa": 35, "carry": 0.67, "c": 500, "clev": 300, "beta": 0.1, "qb_hl": 32, "qb_k": 250,
         "qb_prior": -0.05, "draft": 0.04, "rest": 3, "hfa_lr": 1.0, "playoff": 1.0, "mov": True}


def frame():
    g = D.games()
    g = g[g.season >= 2006].reset_index(drop=True)
    return g


def tune(g, qb, end, first=2008, n_random=320, honour_qb=True, seed=SEED):
    gg = g[g.season <= end].reset_index(drop=True)
    E = Elo(gg, qb)
    m = (gg.season.between(first, end) & gg.result.notna() & (gg.result != 0)).to_numpy()
    y = (gg.result.to_numpy(float)[m] > 0).astype(float)
    grid = dict(GRID)
    if not honour_qb:
        for k in ("c", "clev", "beta", "qb_hl", "qb_k", "qb_prior", "draft"):
            grid[k] = [START[k] if k not in ("c", "clev") else 0]
    ll = lambda p: M.log_loss(y, prob(E.run(p))[m])
    rng = np.random.default_rng(seed)
    start = {**START, **{k: v[0] for k, v in grid.items() if len(v) == 1}}
    best, bp, n = ll(start), dict(start), 1
    for _ in range(n_random):
        p = {k: v[rng.integers(len(v))] for k, v in grid.items()}
        v = ll(p)
        n += 1
        if v < best:
            best, bp = v, p
    for _ in range(6):
        changed = False
        for key, vals in grid.items():
            for x in vals:
                if x == bp[key]:
                    continue
                v = ll({**bp, key: x})
                n += 1
                if v < best - 1e-6:
                    best, bp, changed = v, {**bp, key: x}, True
        if not changed:
            break
    edge = [k for k, v in grid.items() if len(v) > 1 and bp[k] in (v[0], v[-1])]
    return {k: (x.item() if hasattr(x, "item") else x) for k, x in bp.items()}, best, n, edge


if __name__ == "__main__":
    end = int(sys.argv[1])
    g = frame()
    qb = C.qb_logs()
    p, best, n, edge = tune(g, qb, end)
    out = {"end": end, "params": p, "train_log_loss": best, "evaluations": n, "edge_params": edge}
    (D.OUT / f"elo_{end}.json").write_text(json.dumps(out, indent=1))
    print(out)


class EloMix(Elo):
    """Phase II Elo engine, but the pre-game QB term is a mixture over candidate starters (qbcand), as in the SSM.
    cands: list per row of ([(qb,w)], [(qb,w)]), or None -> actual starter (oracle).  Updates always use the actual
    starter / pbp QB log.  Returns (pre-game home win prob under the mixture, Elo diff under the most likely QBs)."""

    def run_mix(self, p, cands=None):
        r, base, Q, last, season = {}, {}, {}, {}, None
        dec = 0.5 ** (1 / p["qb_hl"])
        hadj = 0.0
        out = np.zeros(len(self.rows))
        dd = np.zeros(len(self.rows))

        def val(q):
            pick = self.picks.get(q, np.nan)
            prior = p["qb_prior"] + p["draft"] * (1.0 if pick <= 10 else 0.5 if pick <= 64 else -0.5 if pick != pick else 0.0)
            s, n = Q.get(q, (0.0, 0.0))
            return (s + p["qb_k"] * prior) / (n + p["qb_k"])

        for i, (ssn, gid, h, a, res, home, hq, aq, rest, po) in enumerate(self.rows):
            if ssn != season:
                r = {t: 1500 + p["carry"] * (v - 1500) for t, v in r.items()}
                season = ssn
            if not isinstance(hq, str):
                hq = last.get(h)
            if not isinstance(aq, str):
                aq = last.get(a)
            hl, al = (cands[i] if cands is not None else ([(hq, 1.0)], [(aq, 1.0)]))
            pr, best = 0.0, (-1, 0.0)
            for qh, wh in hl:
                vh = val(qh)
                bh = base.get(h, vh)
                for qa, wa in al:
                    va = val(qa)
                    ba = base.get(a, va)
                    d = (r.get(h, 1500.0) - r.get(a, 1500.0) + (p["hfa"] + hadj if home else 0.0)
                         + p["c"] * ((vh - bh) - (va - ba)) + p["clev"] * (vh - va) + p["rest"] * rest)
                    if po:
                        d *= p["playoff"]
                    pr += wh * wa / sum(w for _, w in hl) / sum(w for _, w in al) * prob(d)
                    if wh * wa > best[0]:
                        best = (wh * wa, d)
            out[i], dd[i] = pr, best[1]
            if res != res:
                continue
            vh, va = val(hq), val(aq)
            bh, ba = base.get(h, vh), base.get(a, va)
            d = (r.get(h, 1500.0) - r.get(a, 1500.0) + (p["hfa"] + hadj if home else 0.0)
                 + p["c"] * ((vh - bh) - (va - ba)) + p["clev"] * (vh - va) + p["rest"] * rest)
            if po:
                d *= p["playoff"]
            e = 1 / (1 + 10 ** (-d / 400))
            s = 0.5 if res == 0 else float(res > 0)
            wd = d if res > 0 else -d
            mult = np.log(abs(res) + 1) * 2.2 / (max(wd, -400) * 0.001 + 2.2) if res != 0 else 1.0
            delta = p["k"] * mult * (s - e)
            r[h], r[a] = r.get(h, 1500.0) + delta, r.get(a, 1500.0) - delta
            if home:
                hadj += p["hfa_lr"] * (s - e)
            base[h] = bh + p["beta"] * (vh - bh)
            base[a] = ba + p["beta"] * (va - ba)
            last[h], last[a] = hq, aq
            for q, epa, n in self.qb.get(gid, []):
                s0, n0 = Q.get(q, (0.0, 0.0))
                Q[q] = (s0 * dec + epa, n0 * dec + n)
        return out, dd
