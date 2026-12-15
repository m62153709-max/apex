"""Tune the strong simple baseline B2 harder (validation only): bins, ridge, train start."""
import json, itertools
import numpy as np
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase3.minutes import data as D, mrun as MR
from labs.basketball.phase3.minutes.min_val import load
f = load(); y = f["min"].to_numpy(float); p = f.p.to_numpy(); res = {}
for s in D.SEASONS_VAL:
    te = (f.season == s).to_numpy(); keep = one_row_per_player(f[f.season == s]); idx = np.where(te)[0][keep]
    te2 = np.zeros(len(f), bool); te2[idx] = True; ok = te2[te]
    for st, b, a in itertools.product([2016, 2020], [20, 30, 45], [3.0, 10.0, 30.0]):
        F, _ = MR.run_baseline(f, (f.season < s).to_numpy(), te, start=st, bins=b, alpha=a)
        c, _, _ = MR.scores(y[te2], p[te2], F[ok]); res.setdefault(f"s{st}_b{b}_a{a}", []).append(float(c.mean()))
best = sorted(res.items(), key=lambda kv: np.mean(kv[1]))[:6]
for k, v in best: print(k, np.round(np.mean(v), 4))
json.dump(res, open(D.P3 / "base_val.json", "w"), indent=1)
