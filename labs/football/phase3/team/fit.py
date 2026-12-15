"""Type-II ML fit of the state-space hyperparameters (prequential Gaussian likelihood of margin and total).
uv run python -m labs.football.phase3.team.fit <variant> <train_end_season>
variants: noqb, full, split, epa  (epa = full + EPA observations)"""
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

from . import data as D, ssm as S

VARIANTS = {"noqb": dict(use_qb=False, split=False, epa=False), "full": dict(use_qb=True, split=False, epa=False),
            "split": dict(use_qb=True, split=True, epa=False), "epa": dict(use_qb=True, split=False, epa=True)}


def names_for(v):
    base = [n for n in S.NAMES if n not in ("kappa", "s_x")]
    if v == "noqb":
        base = [n for n in base if n not in ("sw_q", "rho_q", "ss_q", "tq0", "a0", "a1")]
    if v == "split":
        base = base + list(S.SPLIT_EXTRA)
    if v == "epa":
        base = base + ["kappa", "s_x"]
    return base


def start(v):
    p = dict(S.DEFAULT)
    p.update(S.SPLIT_EXTRA)
    return p


def objective_factory(v, end, g, picks, epa):
    cfg = VARIANTS[v]
    names = names_for(v)
    gg = g[g.season <= end].reset_index(drop=True)

    def f(x):
        p = S.from_vec(x, names, start(v))
        try:
            o = S.run(gg, p, picks, epa=epa if cfg["epa"] else None, split=cfg["split"], score_from=2006,
                      score_to=end, collect=False, use_qb=cfg["use_qb"])
        except Exception:
            return 1e9
        return -o["ll"] / 1e3
    return f, names


def main(v, end):
    g, picks = D.games(), D.draft_pick()
    epa, _ = S.epa_dict() if VARIANTS[v]["epa"] else (None, 0)
    if VARIANTS[v]["epa"]:
        epa, c = S.epa_dict(D.team_game_pbp()[lambda t: t.game_id.str[:4].astype(int) <= end].epa_sum.mean())
    f, names = objective_factory(v, end, g, picks, epa)
    x0 = S.to_vec(start(v), names)
    t = time.time()
    r = minimize(f, x0, method="L-BFGS-B", options={"maxiter": 40, "eps": 2e-2, "ftol": 1e-9})
    p = S.from_vec(r.x, names, start(v))
    out = {"variant": v, "train_end": end, "params": {k: p[k] for k in names}, "neg_ll_k": r.fun, "nfev": int(r.nfev),
           "seconds": time.time() - t, "start_neg_ll_k": f(x0), "msg": str(r.message)}
    (D.OUT / f"theta_{v}_{end}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
