"""Auditor: fairer participation baselines for BB-E19. (1) apply the Out-status cap; (2) boosted learner WITHOUT EB
features tuned on validation 2023-24 over a grid (incl. the frozen hb config), then scored on test.
`OMP_NUM_THREADS=1 uv run python -m labs.audit.phase3_bb.indep_play`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from labs.basketball.phase3.minutes import features as FE, play as PL
from labs.basketball.phase3.minutes.play_val import eb_cached

OUT = Path("labs/audit/phase3_bb/indep_play.json")
ll = lambda y, p: float(np.mean(-(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))))


def g(n, d, lr, mcw=50, cs=0.8):
    return XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr, min_child_weight=mcw, subsample=0.8, colsample_bytree=cs,
                         reg_lambda=5.0, n_jobs=1, random_state=20260101, tree_method="hist")


def main():
    f = FE.build(1).reset_index(drop=True)
    e = eb_cached(f)
    X = PL.xgb_frame(f, e)
    cols = list(X.columns)
    noeb = [i for i, c in enumerate(cols) if c not in ("eb_c", "eb_list", "eb_b2b", "eb_team_q", "prev_played", "prev_listed")]
    X = X.to_numpy(np.float32)[:, noeb]
    y = f.played.to_numpy()
    st = f.status.to_numpy()
    cap = lambda p, s: np.where(s == 1, np.minimum(p, 0.01), p)
    res = {"grid_val": {}}
    grid = {"700_6_.03": (700, 6, .03), "900_7_.02": (900, 7, .02), "400_4_.05": (400, 4, .05)}
    for name, cfg in grid.items():
        v = []
        for s in (2023, 2024):
            tr, te = ((f.season >= 2019) & (f.season < s)).to_numpy(), (f.season == s).to_numpy()
            v.append(ll(y[te], cap(g(*cfg).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], st[te])))
        res["grid_val"][name] = v
        print(name, v, flush=True)
    best = min(res["grid_val"], key=lambda k: np.mean(res["grid_val"][k]))
    res["best_noEB"] = best
    parts = []
    for s in (2025, 2026, 2027):
        tr, te = ((f.season >= 2019) & (f.season < s)).to_numpy(), (f.season == s).to_numpy()
        p = cap(g(*grid[best]).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], st[te])
        parts.append(pd.DataFrame({"event_id": f.game_id[te].astype(str).to_numpy() + "_" + f.athlete_id[te].astype(str).to_numpy(), "p_noEB_auditor": p}))
        print(s, flush=True)
    pd.concat(parts).to_parquet("labs/audit/phase3_bb/indep_play_preds.parquet", index=False)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
