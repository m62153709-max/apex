"""Tune the dynamic filter and the tuned-Elo baseline with the SAME search procedure, window and evaluation budget.

  uv run python -m labs.tennis.phase3.tune_ratings --tour atp
Window: seasons 2014-2023 (all strictly before the 2024-2026 test seasons). Writes data/processed/tennis_p3/ratings_<tour>.json
"""
import argparse
import json
import time

import numpy as np

from apex import PROCESSED
from labs.tennis.phase2 import model as P
from labs.tennis.phase3 import dyn, elo3, prep, search

OUT = PROCESSED / "tennis_p3"
BUDGET = 500

DYN_STEPS = {"q": 1.5e-5, "qs": 1.5e-5, "v_entry": 0.3, "vs_h": 0.02, "vs_c": 0.02, "vs_g": 0.03, "kappa5": 0.15, "lam": 0.2,
             "eta": 0.2, "a_young": 0.05, "a_old": 0.05, "rust_var": 0.02, "rust_mean": 0.05, "ret_var": 0.02,
             "beta_r": 0.1, "e0": 0.1}
DYN_BOUNDS = {"q": (1e-7, 5e-3), "qs": (0, 5e-3), "v_entry": (0.05, 10), "vs_h": (1e-3, 2), "vs_c": (1e-3, 2),
              "vs_g": (1e-3, 2), "kappa5": (0.5, 3), "lam": (0, 1), "eta": (-1.5, 1.5), "a_young": (-1, 1), "a_old": (-1, 1),
              "rust_var": (0, 1), "rust_mean": (-1, 1), "ret_var": (0, 1), "beta_r": (0, 2), "e0": (-2, 2)}
ELO_STEPS = {"c": 60.0, "mov": 0.3, "idle": 0.1, "smult": 0.3, "spow": 0.1, "w_s": 0.15, "kappa5": 0.15, "beta_r": 10.0, "e0": 20.0}
ELO_BOUNDS = {"c": (10, 2000), "mov": (0, 3), "idle": (0, 1), "smult": (0.1, 5), "spow": (0, 1), "w_s": (0, 1), "kappa5": (0.5, 3),
              "beta_r": (0, 200), "e0": (-200, 200)}


def objective(A, y, mask, runner):
    def obj(hp):
        o = runner(A, hp)
        return search.cal_loss(o["z_A"], y, mask)[0]
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tour", required=True)
    ap.add_argument("--budget", type=int, default=BUDGET)
    a = ap.parse_args()
    tour, budget = a.tour, a.budget
    OUT.mkdir(parents=True, exist_ok=True)
    A = prep.arrays(P.matches(tour))
    y = A["a_is_w"].astype(float)
    mask = (A["season"] >= search.TUNE[0]) & (A["season"] <= search.TUNE[1])
    res = {}
    t0 = time.time()
    for name, runner, hp0, steps, bounds in (
            ("elo", lambda A_, hp: elo3.run(A_, hp, 2023), elo3.HP0, ELO_STEPS, ELO_BOUNDS),
            ("dyn", lambda A_, hp: dyn.run(A_, hp, dyn.ALL_ON, 2023), dyn.HP0, DYN_STEPS, DYN_BOUNDS)):
        obj = objective(A, y, mask, runner)
        hp, val, ev = search.coord_search(obj, hp0, steps, bounds, budget, log=lambda s, n=name: print(tour, n, s, flush=True))
        tau = search.cal_loss(runner(A, hp)["z_A"], y, mask)[1]
        res[name] = {"hp": hp, "tune_loss": val, "tau": tau, "evals": ev, "budget": budget}
        print(tour, name, res[name], round(time.time() - t0), "s", flush=True)
    (OUT / f"ratings_{tour}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
