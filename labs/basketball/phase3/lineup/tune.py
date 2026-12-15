"""Select RAPM hyper-parameters on stint-level rolling-origin holdout over validation seasons 2022-2024 only
(months 2021-10 .. 2024-07; each month predicted from a fit on strictly earlier months). Results -> rapm_tuning.json."""
import itertools
import json
import pickle
import time

import numpy as np

from labs.basketball.phase3.lineup import rapm as R
from labs.basketball.phase3.lineup.stints import OUT

VAL = [m for m in R.months_of({"2021-10": 1, "2024-07": 1})]
LOG = OUT / "rapm_tuning.json"


def main():
    D = R.Data(pickle.load(open(OUT / "obs_monthly.pkl", "rb")))
    box = R.Box(pickle.load(open(OUT / "boxfeat.pkl", "rb")), D)
    res = json.loads(LOG.read_text()) if LOG.exists() else {}
    nullp = R.ridge_path(D, 1e12, None, set(VAL))
    null = R.hold_loss(D, nullp, VAL)
    res["null"] = null
    print("null (intercept+hca only)", round(null, 2), "sigma2", round(D.sigma2, 1), flush=True)
    # M1
    for hl, lam in itertools.product([None, 24, 12], [1000, 1800, 3000, 10000, 30000, 100000]):
        key = f"ridge|hl={hl}|lam={lam}"
        if key in res:
            continue
        t = time.time()
        res[key] = R.hold_loss(D, R.ridge_path(D, lam, hl, set(VAL)), VAL)
        print(key, round(res[key], 3), "gain vs null %.3f" % (100 * (1 - res[key] / null)), round(time.time() - t), "s", flush=True)
        LOG.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
