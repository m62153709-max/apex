"""Coordinate search without grid edges: each parameter moves by an adaptive step in either direction, steps double
after success and halve after failure, until the step is below tolerance or the evaluation budget is spent."""
import math

import numpy as np
from scipy.optimize import minimize_scalar

TUNE = (2014, 2023)  # rolling-origin selection window: strictly before the 2024-2026 test seasons


def cal_loss(z, y, mask):
    """Mean log loss of sigmoid(tau * z) with tau chosen to minimise it (1-D, on the tuning window only)."""
    zz, yy = z[mask], y[mask]
    sgn = np.where(yy == 1, 1.0, -1.0)

    def f(tau):
        return float(np.mean(np.logaddexp(0.0, -tau * sgn * zz)))
    r = minimize_scalar(f, bounds=(0.05, 5.0), method="bounded", options={"xatol": 1e-4})
    return r.fun, r.x


def coord_search(obj, hp0, steps, bounds, budget, log=None, min_rel=0.04):
    """steps: absolute initial step per param; bounds: (lo, hi). Minimises obj(hp). Returns (best_hp, best_val, evals)."""
    hp = dict(hp0)
    best = obj(hp)
    evals = 1
    st = dict(steps)
    init = dict(steps)
    while evals < budget:
        improved = False
        for k in hp:
            if evals >= budget:
                break
            lo, hi = bounds.get(k, (-math.inf, math.inf))
            for sgn in (1, -1):
                x = min(max(hp[k] + sgn * st[k], lo), hi)
                if x == hp[k]:
                    continue
                v = obj({**hp, k: x})
                evals += 1
                if v < best - 1e-7:
                    hp[k], best, improved = x, v, True
                    st[k] *= 1.6
                    break
            else:
                st[k] *= 0.5
        if log:
            log(f"evals {evals} best {best:.5f}")
        if not improved and all(st[k] < min_rel * init[k] for k in st):
            break
    return hp, best, evals
