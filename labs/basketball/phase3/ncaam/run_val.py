"""Validation-only comparison (seasons 2020-2022) of engines x heads, plus Phase I baselines. Selects the frozen spec.
Never touches seasons >= 2023."""
import sys
import numpy as np
import pandas as pd
from apex import experiment
from apex.metrics import log_loss, crps_gaussian_each
from labs.basketball.phase3.ncaam import data as D, stage

ENG = sys.argv[1:] or ["elo", "kf", "kfc"]
HEADS = ["G0", "G1", "G1v", "T1", "T1v", "M1"]
rows = []
for e in ENG:
    s = pd.read_parquet(D.P3 / f"sig_{e}.parquet")
    s = s[s.season <= 2022]
    if e == "elo":
        s["mu"] = s.elo / 25.0
        s["v"] = 0.0
    hs = [h for h in HEADS if not (e == "elo" and h.endswith("v"))]
    d, out = stage.eval_heads(s, hs, [2020, 2021, 2022])
    t = stage.summarize(d, out, None)
    t.insert(0, "engine", e)
    rows.append(t)
    print(t.to_string(), flush=True)
res = pd.concat(rows)
res.to_csv(D.P3 / "val_table.csv", index=False)
# Phase I baselines on val
for eid, col, kind in (("BB-E06", "logit_full", "p"), ("BB-E06", "elo_mov", "p"), ("BB-E07", "ridge_full", "mu")):
    m, p = experiment.load(eid)
    v = p[p.split == "val"]
    if kind == "p":
        print(eid, col, "val logloss", log_loss(v.y.to_numpy(float), v["p__" + col].to_numpy(float)), len(v))
    else:
        print(eid, col, "val crps", crps_gaussian_each(v.y.to_numpy(float), v["mu__" + col].to_numpy(float), v["sigma__" + col].to_numpy(float)).mean())
