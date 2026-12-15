"""Participation round 2 (validation only): boosted learner on hierarchical EB features, ablation, horizons."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from apex import SEED
from apex.metrics import log_loss
from labs.basketball.phase2 import models as M
from labs.basketball.phase3.minutes import data as D, features as FE, play as PL
from labs.basketball.phase3.minutes.play_val import eb_cached

def gbm(n, d, lr=0.04):
    return XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr, min_child_weight=50, subsample=0.8,
                         colsample_bytree=0.8, reg_lambda=5.0, n_jobs=2, random_state=SEED, tree_method="hist")

def cap(p, st): return np.where(st == 1, np.minimum(p, 0.01), p)

def main():
    f = FE.build(1).reset_index(drop=True); e = eb_cached(f)
    y = f.played.to_numpy()
    X = PL.xgb_frame(f, e).to_numpy(np.float32)
    noeb = [i for i, c in enumerate(PL.xgb_frame(f.head(3), e.head(3)).columns) if c not in ("eb_c", "eb_list", "eb_b2b", "eb_team_q", "prev_played", "prev_listed")]
    res, tried = {}, 0
    for s in D.SEASONS_VAL:
        tr = ((f.season >= 2019) & (f.season < s)).to_numpy(); te = (f.season == s).to_numpy()
        for n, d, lr in ((500, 5, .04), (700, 6, .03), (500, 6, .04), (900, 7, .02), (700, 5, .03)):
            p = cap(gbm(n, d, lr).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], f.status.to_numpy()[te]); tried += 1
            res.setdefault(f"hb_xgb_{n}_{d}_{lr}", []).append(log_loss(y[te], p))
        p = cap(gbm(700, 6, .03).fit(X[tr][:, noeb], y[tr]).predict_proba(X[te][:, noeb])[:, 1], f.status.to_numpy()[te]); tried += 1
        res.setdefault("xgb_noEB_700_6", []).append(log_loss(y[te], p))
        print(s, {k: round(v[-1], 5) for k, v in res.items()}, flush=True)
    json.dump({"val": res, "n_variants": tried}, open(D.P3 / "play_val2.json", "w"), indent=1)

if __name__ == "__main__":
    main()
