"""REDUCED search for the possession model (each evaluation ~minutes on the shared machine): start from the margin-filter
optimum mapped to efficiency units, then 5 rounds x 4 perturbed candidates (n=21 incl. start). Same objective as tune.py."""
import json
import numpy as np
from labs.basketball.phase3.ncaam import data as D, tune, kfp

START = dict(rho=0.69, tau_u=4.8, tau_c=0.6, q=3e-4, sig_e=11.5, clip=25.0, new_off=7.8, v_new=130.0, h0=5.0, q_h=1.5e-4,
             rho_p=0.8, tau_up=1.5, tau_cp=1.0, q_p=0.003, sig_p=5.0)
SPACE = {"rho": ("u", 0.4, 1.0), "tau_u": ("l", 1, 12), "tau_c": ("l", 0.05, 5), "q": ("l", 1e-5, 0.02),
         "sig_e": ("u", 8, 18), "clip": ("u", 12, 60), "new_off": ("u", 0, 20), "rho_p": ("u", 0.4, 1.0),
         "q_p": ("l", 1e-4, 0.02), "sig_p": ("u", 3, 8)}


def ev(P):
    g = tune._games()
    r = kfp.run(g, P, until_season=2022)
    return tune.objective_from_signal(g, r.mu.to_numpy())


if __name__ == "__main__":
    f = D.P3 / "tune_kfp.json"
    trials = [{"params": START, "obj": ev(START)}]
    print("start", trials[0]["obj"], flush=True)
    rng = np.random.default_rng(11)
    for rnd in range(5):
        best = min(trials, key=lambda t: t["obj"])["params"]
        for _ in range(4):
            c = tune.perturb(SPACE, best, rng, 0.25 if rnd < 3 else 0.1)
            trials.append({"params": {**START, **c}, "obj": ev({**START, **c})})
        print("round", rnd, min(t["obj"] for t in trials), flush=True)
        f.write_text(json.dumps(trials, indent=1))
