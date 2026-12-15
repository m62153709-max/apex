"""Participation: validation-only selection (seasons 2023, 2024; walk-forward from 2019)."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from apex import SEED
from apex.metrics import log_loss
from labs.basketball.phase2 import models as M
from labs.basketball.phase3.minutes import data as D, features as FE, play as PL

def eb_cached(f):
    p = D.P3 / "eb_h1.parquet"
    if p.exists():
        return pd.read_parquet(p)
    e = PL.eb_features(f); e.to_parquet(p, index=False); return e

def main():
    f = FE.build(1).reset_index(drop=True)
    e = eb_cached(f)
    X, cls = PL.design(f, e)
    lc = M.STATUS_ONEHOT + ["submitted", "share3", "share10", "miss"]
    labc = lc + ["vacn_"]  # placeholder
    f["vacn_"] = f.vac / 100
    out, tried = [], 0
    res = {}
    for s in D.SEASONS_VAL:
        tr = ((f.season >= 2019) & (f.season < s)).to_numpy(); te = (f.season == s).to_numpy()
        y = f.played.to_numpy()
        r = {}
        for C in (0.03, 0.1, 0.3, 1.0):
            r[f"mine_C{C}"] = PL.PlayModel(C).fit(X[tr], y[tr]).predict(X[te]); tried += 1
        # baselines
        for C in (0.1, 1.0, 10.0):
            lab = lc + ["vacn_", "vac_use", "newvac", "opp_vac"]
            Z = f[lab].to_numpy(float)
            r[f"logit_abs_C{C}"] = LogisticRegression(C=C, max_iter=2000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]; tried += 1
        r["xgb_p2"] = M.p_play(M.fit_pplay(f[tr]), f[te])
        # strongest generic: xgb with all new features (same information)
        ext = pd.concat([f[M.PPLAY + ["b2b", "w3", "w7", "g7", "kf_m", "absm", "vac", "newvac"]], e], axis=1)
        for n, d in ((350, 4), (500, 5), (250, 3)):
            m = XGBClassifier(n_estimators=n, max_depth=d, learning_rate=0.04, min_child_weight=50, subsample=0.8,
                              colsample_bytree=0.8, reg_lambda=5.0, n_jobs=2, random_state=SEED, tree_method="hist")
            m.fit(ext[tr].to_numpy(np.float32), y[tr]) if False else m.fit(ext.loc[tr].to_numpy(np.float32), y[tr])
            p = m.predict_proba(ext.loc[te].to_numpy(np.float32))[:, 1]
            r[f"xgb_new_n{n}_d{d}"] = np.where(f.status.to_numpy()[te] == 1, np.minimum(p, 0.01), p); tried += 1
        for k, p in r.items():
            res.setdefault(k, []).append(log_loss(y[te], np.clip(p, 1e-4, 1 - 1e-4)))
        print(s, {k: round(v[-1], 5) for k, v in res.items()}, flush=True)
    json.dump({"val_logloss": res, "n_variants": tried}, open(D.P3 / "play_val.json", "w"), indent=1)

if __name__ == "__main__":
    main()
