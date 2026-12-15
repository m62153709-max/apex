"""Compute rating paths (month -> theta) for every month with the validation-selected hyper-parameters; cache to paths.pkl."""
import json
import pickle

import numpy as np

from labs.basketball.phase3.lineup import rapm as R
from labs.basketball.phase3.lineup.stints import OUT


def main():
    D = R.Data(pickle.load(open(OUT / "obs_monthly.pkl", "rb")))
    box = R.Box(pickle.load(open(OUT / "boxfeat.pkl", "rb")), D)
    ch = json.loads((OUT / "rapm_choice.json").read_text())
    r, b, k = ch["ridge"], ch["bpm"], ch["kalman"]
    paths = {}
    paths["ridge"] = R.ridge_path(D, r["lam"], r["hl"])
    paths["ridge_static"] = R.ridge_path(D, 3000, None)
    bp, pri = R.bpm_prior_path(D, box, b["lam1"], b["lam2"], b["hl"])
    paths["bpm"], paths["bpm_prior_mean"] = bp, pri
    kw = dict(tau0=k["tau0"], q_month=k["q_month"], q_season=k["q_season"], drift=k["drift"], kappa=k["kappa"])
    paths["kalman"], paths["kalman_var"] = R.kalman_path(D, box, **kw)
    kw0 = dict(kw, drift=0.0, kappa=0.0)
    paths["kalman_plain"], _ = R.kalman_path(D, box, **kw0)
    paths["kalman_bpmnew"], _ = R.kalman_path(D, box, prior_path=pri, **kw)
    paths["ids"] = D.ids
    pickle.dump(paths, open(OUT / "paths.pkl", "wb"), protocol=4)
    print({k_: len(v) for k_, v in paths.items()})


if __name__ == "__main__":
    main()
