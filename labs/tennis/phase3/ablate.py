"""Component ablations of the dynamic filter (descriptive; each ablation re-searched with a 50-evaluation budget
from the tuned optimum with half-size initial steps). Reports stand-alone calibrated log loss (tau fitted on 2014-2023).
  uv run python -m labs.tennis.phase3.ablate --tour atp
"""
import argparse
import json

import numpy as np

from apex import PROCESSED
from labs.tennis.phase2 import model as P
from labs.tennis.phase3 import dyn, prep, search, tune_ratings as TR

OUT = PROCESSED / "tennis_p3"
ABL = ["unc", "surface", "vol", "age", "rust", "ret", "rankprior", "margin", "bo5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tour", required=True)
    ap.add_argument("--budget", type=int, default=50)
    a = ap.parse_args()
    rat = json.loads((OUT / f"ratings_{a.tour}.json").read_text())
    A = prep.arrays(P.matches(a.tour))
    y = A["a_is_w"].astype(float)
    tune = (A["season"] >= 2014) & (A["season"] <= 2023)
    val = (A["season"] >= 2021) & (A["season"] <= 2023)
    test = A["season"] >= 2024
    res = {}
    for name in ["full"] + ABL:
        on = {**dyn.ALL_ON, **({name: False} if name != "full" else {})}
        runner = lambda A_, hp, on=on: dyn.run(A_, hp, on)
        hp0 = rat["dyn"]["hp"]
        if name != "full":
            obj = lambda hp, runner=runner: search.cal_loss(runner(A, hp)["z_A"], y, tune)[0]
            hp, v, ev = search.coord_search(obj, hp0, {k: s * 0.5 for k, s in TR.DYN_STEPS.items()}, TR.DYN_BOUNDS, a.budget)
        else:
            hp, ev = hp0, 0
        o = runner(A, hp)
        l, tau = search.cal_loss(o["z_A"], y, tune)
        p = 1 / (1 + np.exp(-tau * o["z_A"]))
        nll = -np.log(np.where(y == 1, p, 1 - p))
        sparse = o["n_min"] < 30
        res[name] = {"tune": float(nll[tune].mean()), "val": float(nll[val].mean()), "test": float(nll[test].mean()),
                     "test_sparse": float(nll[test & sparse].mean()), "n_sparse": int((test & sparse).sum()),
                     "evals": ev, "tau": tau}
        print(a.tour, name, res[name], flush=True)
    (OUT / f"ablation_{a.tour}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
