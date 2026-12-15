"""Future-perturbation test of the MLB-E25 dynamic filter and league_logit: scramble every PA outcome after a cut day;
abilities and league offsets of rows on/before the cut must not change.  uv run python -m labs.audit.phase3.mlb_dyn_leak"""
import json
import numpy as np
from apex import ROOT
from labs.baseball.phase3 import dynpa as Y, run_e25 as R
pa = Y.prep()
hp = json.load(open(R.W / "hp.json"))
v0b, v0p = Y.base_variance(pa) * np.array(hp["mv"]), Y.base_variance(pa, True) * np.array(hp["mv"])
r = np.array(hp["r"]); qb, qp = r * v0b / 365, r * v0p / 365
def go(p):
    lg = Y.league_logit(p); ix = Y.Index(p)
    Ab, Ap, V, _ = Y.run_filter(ix, lg, v0b, v0p, qb, qp, hp["kappa"])
    return lg, Ab, Ap, V
cut = int(pa.day[pa.season == 2024].quantile(0.4))
late = (pa.day > cut).to_numpy()
p2 = pa.copy(); rng = np.random.default_rng(5)
p2.loc[late, "cls"] = rng.permutation(pa.cls.to_numpy()[late])
a, b = go(pa), go(p2)
pre = ~late
out = {"cut_day": cut, "n_pre": int(pre.sum()), "n_perturbed": int(late.sum()),
       "max_change_pre": {n: float(np.abs(x[pre] - y[pre]).max()) for n, x, y in zip(("league", "Ab", "Ap", "Vtot"), a, b)},
       "max_change_late_(power)": {n: float(np.abs(x[late] - y[late]).max()) for n, x, y in zip(("league", "Ab", "Ap", "Vtot"), a, b)}}
print(out); json.dump(out, open(ROOT / "labs/audit/phase3/mlb_dyn_leak.json", "w"), indent=1)
