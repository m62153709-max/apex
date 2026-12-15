"""Report tables from the saved prediction files (numbers are computed, never typed)."""
import json
import numpy as np
import pandas as pd
from apex import metrics as M
from labs.basketball.phase3.ncaam import data as D, evalkit as E, heads as H

pd.set_option("display.width", 250)
w = pd.read_parquet(D.P3 / "win_preds.parquet")
m = pd.read_parquet(D.P3 / "margin_preds.parquet")
out = {}
test = w[w.split == "test"]
names = [c[3:] for c in w if c.startswith("p__")]
rows = []
for n in names:
    l = E.ll(test.y, test["p__" + n])
    r = {"model": n, "n": len(test), "logloss": l.mean(), "brier": M.brier(test.y.to_numpy(float), test["p__" + n].to_numpy(float)),
         "ece": M.ece(test.y.to_numpy(float), test["p__" + n].to_numpy(float))}
    for b in ("phase1_logit_full", "elo_tuned_G0"):
        bb = E.boot(l - E.ll(test.y, test["p__" + b]), test.event_time.astype(str).str[:10])
        r[f"d_vs_{b}"] = f"{bb['mean']:+.4f} [{bb['ci95'][0]:+.4f},{bb['ci95'][1]:+.4f}]"
    rows.append(r)
t_win = pd.DataFrame(rows).sort_values("logloss")
print("WIN TEST 2023-2027\n", t_win.to_string(index=False))
rows = []
for n in names:
    r = {"model": n}
    for s in sorted(test.season.unique()):
        x = test[test.season == s]
        r[s] = E.ll(x.y, x["p__" + n]).mean()
    rows.append(r)
print("by season\n", pd.DataFrame(rows).round(4).to_string(index=False))
print("VAL 2020-22\n", pd.DataFrame([{"model": n, "logloss": E.ll(w[w.split == 'val'].y, w[w.split == 'val']['p__' + n]).mean()} for n in names]).round(5).to_string(index=False))
# margin
mn = [c[3:] for c in m if c.startswith("q__")]
tm = m[m.split == "test"]
rows = []
base_crps = {}
for n in mn:
    q = np.stack(tm["q__" + n].to_numpy())
    base_crps[n] = M.quantile_crps_each(tm.y.to_numpy(float), q, H.LEVELS)
rows = []
for n in mn:
    c = base_crps[n]
    q = np.stack(tm["q__" + n].to_numpy())
    cov = {lv: float(np.mean((tm.y.to_numpy() >= q[:, i0]) & (tm.y.to_numpy() <= q[:, i1])))
           for lv, (i0, i1) in {"cov50": (list(H.LEVELS).index(0.25), list(H.LEVELS).index(0.75)),
                                "cov80": (list(H.LEVELS).index(0.1), list(H.LEVELS).index(0.9)),
                                "cov95": (list(H.LEVELS).index(0.025), list(H.LEVELS).index(0.975))}.items()}
    r = {"model": n, "n": len(tm), "crps": c.mean(), **cov}
    for b in ("phase1_ridge_full", "kf_G0"):
        bb = E.boot(c - base_crps[b], tm.event_time.astype(str).str[:10])
        r["d_vs_" + b] = f"{bb['mean']:+.4f} [{bb['ci95'][0]:+.4f},{bb['ci95'][1]:+.4f}]"
    rows.append(r)
print("MARGIN TEST\n", pd.DataFrame(rows).sort_values("crps").round(4).to_string(index=False))
# extremes
for n in ("phase1_logit_full", "elo_tuned_G0", "kf_G0", "kf_T1v"):
    t = E.extreme_table(test.y, test["p__" + n])
    print("extremes", n, "\n", t.round(4).to_string(index=False))
# subgroups
test = test.assign(min_gp=test.group__minplayed)
groups = {"all": test.y == test.y, "conference": test.group__conf == 1, "non-conference": test.group__conf == 0,
          "neutral": test.group__neutral == 1, "home": test.group__neutral == 0,
          "min_gp<=5": test.min_gp <= 5, "min_gp 6-10": (test.min_gp > 5) & (test.min_gp <= 10), "min_gp>10": test.min_gp > 10,
          "fav>=0.90 (kf)": np.maximum(test.p__kf_G0, 1 - test.p__kf_G0) >= 0.90,
          "fav 0.5-0.7 (kf)": np.maximum(test.p__kf_G0, 1 - test.p__kf_G0) < 0.70,
          "season 2027": test.season == 2027, "season 2023-26": test.season < 2027}
sg = E.subgroup_table(test, ["phase1_logit_full", "elo_tuned_G0", "kf_G0", "kf_T1v", "kfc_G0", "kfp_G0"], groups)
print("SUBGROUPS (log loss)\n", sg.round(4).to_string(index=False))
sg.to_csv(D.P3 / "subgroups.csv", index=False)
t_win.to_csv(D.P3 / "win_table.csv", index=False)
pd.DataFrame(rows).to_csv(D.P3 / "margin_table.csv", index=False)
# paired sd of differences (sample size)
dd = E.ll(test.y, test.p__kf_G0) - E.ll(test.y, test.p__elo_tuned_G0)
print("sd of per-game diff kf-elo", dd.std(), "kf-p1", (E.ll(test.y, test.p__kf_G0) - E.ll(test.y, test.p__phase1_logit_full)).std())
