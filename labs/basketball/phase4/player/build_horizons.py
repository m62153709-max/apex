"""Build Phase II-style research frames at extra injury cutoffs (own output dir; Phase II files untouched).
usage: build_horizons.py 3 12 36"""
import sys
import pandas as pd
from labs.basketball.phase2 import research as R, pipeline as P
from labs.basketball.phase4.player import common as C

if __name__ == "__main__":
    data = R.base_data()
    g, p, inj = data
    for h in [int(a) for a in sys.argv[1:]]:
        path = C.OUT / f"frame_h{h}.parquet"
        if path.exists():
            continue
        f = P.frame(g, p, P.status_for(inj, g, h), first_season=2015)
        f.to_parquet(path, index=False)
        print(h, f.shape, f.groupby("season").submitted.mean().round(2).to_dict(), flush=True)
