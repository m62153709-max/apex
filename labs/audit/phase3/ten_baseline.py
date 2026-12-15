"""Is the TEN-E19/E20 Elo baseline under-tuned?  Continue the lab's own coordinate search on elo3 from its optimum with a
larger budget on the SAME window (2014-2023), plus perturbed restarts; evaluate on test 2024-26 with tau fitted on 2014-23.
  uv run python -m labs.audit.phase3.ten_baseline atp 250"""
import json
import sys
import time
import numpy as np
from apex import ROOT, PROCESSED
from labs.tennis.phase2 import model as P
from labs.tennis.phase3 import elo3, dyn, prep, search, tune_ratings as TR

tour, budget = sys.argv[1], int(sys.argv[2])
rat = json.loads((PROCESSED / "tennis_p3" / f"ratings_{tour}.json").read_text())
A = prep.arrays(P.matches(tour))
y = A["a_is_w"].astype(float)
tune = (A["season"] >= 2014) & (A["season"] <= 2023)
test = (A["season"] >= 2024)
def ll(z, tau, m): 
    p = 1 / (1 + np.exp(-tau * z[m])); yy = y[m]
    return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
def evalhp(hp, runner):
    o = runner(A, hp); z = o["z_A"]
    v, tau = search.cal_loss(z, y, tune)
    return v, tau, ll(z, tau, test)
elo_run = lambda A_, hp: elo3.run(A_, hp, 2023)
full = lambda A_, hp: elo3.run(A_, hp)
out = {"lab_elo": None}
v, tau, te = evalhp(rat["elo"]["hp"], full); out["lab_elo"] = {"tune": v, "tau": tau, "test": te}
v, tau, te = evalhp(rat["dyn"]["hp"], lambda A_, hp: dyn.run(A_, hp)); out["lab_dyn"] = {"tune": v, "tau": tau, "test": te}
print(out, flush=True)
obj = TR.objective(A, y, tune, elo_run)
starts = {"continue": dict(rat["elo"]["hp"])}
rng = np.random.default_rng(3)
jit = {k: (v * float(np.exp(rng.normal(0, 0.25))) if k not in ("e0",) else v + rng.normal(0, 20)) for k, v in rat["elo"]["hp"].items()}
for k, (lo, hi) in TR.ELO_BOUNDS.items(): jit[k] = min(max(jit[k], lo), hi)
starts["jitter"] = jit
t0 = time.time()
for nm, hp0 in starts.items():
    hp, val, ev = search.coord_search(obj, hp0, TR.ELO_STEPS, TR.ELO_BOUNDS, budget)
    v, tau, te = evalhp(hp, full)
    out[nm] = {"hp": hp, "tune": v, "tau": tau, "test": te, "evals": ev, "secs": round(time.time() - t0)}
    print(nm, out[nm], flush=True)
json.dump(out, open(ROOT / f"labs/audit/phase3/ten_baseline_{tour}.json", "w"), indent=1)
