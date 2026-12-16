"""Summaries for perf_run output: python summ_perf.py val|test"""
import sys, json
import numpy as np, pandas as pd
from labs.basketball.phase4.player import common as C, perf_engine as E, perf_run as PR

def load(stage, stat, name, seasons):
    a = [np.load(C.OUT / f"perf_{stage}_{stat}_{name}_{s}.npz", allow_pickle=True) for s in seasons]
    return np.concatenate([x["crps"] for x in a]), np.concatenate([x["logs"] for x in a]), np.concatenate([x["date"] for x in a])

if __name__ == "__main__":
    stage = sys.argv[1]; seasons = C.VAL if stage == "val" else C.TEST
    names = list(PR.ALLV) if stage == "val" else json.load(open(C.OUT / "frozen_perf.json"))["variants"]
    rows = []
    for stat in E.STATS:
        base = load(stage, stat, "base_new", seasons)[0].mean()
        for n in names:
            c, l, d = load(stage, stat, n, seasons)
            rows.append((stat, n, c.mean(), l.mean(), c.mean() - base))
    df = pd.DataFrame(rows, columns=["stat", "variant", "crps", "logs", "d_vs_base_new"])
    print(df.pivot(index="variant", columns="stat", values="crps").round(5).to_string())
    print((df.pivot(index="variant", columns="stat", values="d_vs_base_new") * 1000).round(2).to_string())
