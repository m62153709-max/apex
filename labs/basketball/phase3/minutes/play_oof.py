"""Walk-forward out-of-fold participation probabilities for seasons 2020-2027 (train: 2019..s-1), frozen config.
Saved to play_oof.parquet (key -> p). Used by the minutes models for the conservation slack."""
import json
import numpy as np
import pandas as pd
from labs.basketball.phase3.minutes import data as D, features as FE, play as PL
from labs.basketball.phase3.minutes.play_val import eb_cached
from labs.basketball.phase3.minutes.play_val2 import gbm, cap

def main(n=700, d=6, lr=0.03):
    f = FE.build(1).reset_index(drop=True); e = eb_cached(f)
    X = PL.xgb_frame(f, e).to_numpy(np.float32); y = f.played.to_numpy()
    out = np.full(len(f), np.nan)
    for s in range(2020, 2028):
        tr = ((f.season >= 2019) & (f.season < s)).to_numpy(); te = (f.season == s).to_numpy()
        out[te] = cap(gbm(n, d, lr).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], f.status.to_numpy()[te])
        print(s, flush=True)
    pd.DataFrame({"key": f.key, "p": out}).to_parquet(D.P3 / "play_oof.parquet", index=False)

if __name__ == "__main__":
    import sys
    main(*[float(a) if '.' in a else int(a) for a in sys.argv[1:]])
