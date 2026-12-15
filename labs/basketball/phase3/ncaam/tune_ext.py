"""Second local stage for kf with widened bounds (first search hit bounds: tau_u, tau_c, q). Appends to tune_kf.json."""
import json
import numpy as np
from multiprocessing import Pool
from labs.basketball.phase3.ncaam import data as D, tune

WIDE = {"rho": ("u", 0.4, 1.0), "tau_u": ("l", 0.5, 15), "tau_c": ("l", 0.02, 5), "q": ("l", 1e-5, 0.05),
        "q_h": ("l", 1e-5, 1e-3), "sig": ("u", 8, 14), "sig_gap": ("u", 0, 0.3), "clip": ("u", 12, 60),
        "new_off": ("u", 0, 20), "v_new": ("l", 9, 400)}
if __name__ == "__main__":
    f = D.P3 / "tune_kf.json"
    trials = json.loads(f.read_text())
    rng = np.random.default_rng(7)
    for rnd in range(4):
        best = min(trials, key=lambda t: t["obj"])["params"]
        cands = [tune.perturb(WIDE, best, rng, 0.35 if rnd < 2 else 0.12) for _ in range(12)]
        for c, v in zip(cands, [tune.eval_kf(c) for c in cands]):
            trials.append({"params": c, "obj": v})
        print("ext round", rnd, min(t["obj"] for t in trials), flush=True)
        f.write_text(json.dumps(trials, indent=1))
    b = min(trials, key=lambda t: t["obj"])
    print("ext best", b, len(trials))
