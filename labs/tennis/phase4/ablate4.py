"""Phase IV tennis ablations (pre-registered in research/reports/mlb_tennis_phase4_prereg.md, section 4).
Stages (resumable; each search result is a checkpoint file in data/processed/tennis_p4/):
  search : tune every variant on the 2014-2023 window only, same coordinate search / steps / bounds / 220-evaluation budget.
           Prints tuning-window loss only.  uv run python -m labs.tennis.phase4.ablate4 search --tour atp
  eval   : ONE test evaluation per tour from the checkpoints, saves TEN-E27 (ATP) / TEN-E28 (WTA) and a json summary.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from apex import PROCESSED, experiment, metrics as M
from labs.tennis.phase2 import model as P
from labs.tennis.phase3 import dyn, elo3, prep, search, tune_ratings as TR

OUT = PROCESSED / "tennis_p4"
OUT.mkdir(parents=True, exist_ok=True)
BUDGET = 220
DRY = False
ALL = dyn.ALL_ON
DYN_IRREL = {  # parameters that have no effect when a component is off -> frozen (not searched, not counted)
    "unc": [], "surface": ["vs_h", "vs_c", "vs_g", "qs"],
    "decay": ["q", "qs", "eta", "a_young", "a_old", "rust_var", "rust_mean", "ret_var"],
    "hier": ["vs_h", "vs_c", "vs_g", "qs"]}
DYN_ON = {"unc": {"unc": False}, "surface": {"surface": False},
          "decay": {"vol": False, "age": False, "rust": False, "ret": False}, "hier": {"surface": False}}
ELO_FIX = {"elo_nosurf": {"w_s": 0.0, "smult": 1.0}, "elo_plain": {"w_s": 0.0, "smult": 1.0, "mov": 0.0, "idle": 1.0, "spow": 0.0}}


def split_A(A):
    """Hierarchy removed: every (player, surface) pair is an independent player with no shared overall ability."""
    B = dict(A)
    B["w"], B["l"] = A["w"] * 4 + A["surf"], A["l"] * 4 + A["surf"]
    B["nplayers"] = A["nplayers"] * 4
    return B


def runner_for(name, A, Ah):
    if name == "dyn_full":
        return lambda hp: dyn.run(A, hp, ALL)
    if name.startswith("elo"):
        return lambda hp: elo3.run(A, hp)
    base = name.split("__")[0]
    on = {**ALL, **DYN_ON[base]}
    AA = Ah if base == "hier" else A
    return lambda hp: dyn.run(AA, hp, on)


def variants():
    v = ["elo_nosurf", "elo_plain"] + [f"{a}__{s}" for a in DYN_IRREL for s in ("cold", "warm")]
    return v


def search_one(tour, name, A, Ah, y, mask, rat):
    f = OUT / f"search_{tour}_{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    if name.startswith("elo"):
        fix = ELO_FIX[name]
        hp0 = {**elo3.HP0, **fix}
        steps, bounds = TR.ELO_STEPS, {**TR.ELO_BOUNDS, **{k: (v, v) for k, v in fix.items()}}
    else:
        base, start = name.split("__")
        h0 = dyn.HP0 if start == "cold" else rat["dyn"]["hp"]
        fix = {k: (0.0 if base == "decay" else h0[k]) for k in DYN_IRREL[base]}
        hp0 = {**h0, **fix}
        steps, bounds = TR.DYN_STEPS, {**TR.DYN_BOUNDS, **{k: (v, v) for k, v in fix.items()}}
    runner = runner_for(name, A, Ah)
    t0 = time.time()
    obj = TR.objective(A, y, mask, lambda A_, hp: runner(hp))
    hp, val, ev = search.coord_search(obj, hp0, steps, bounds, BUDGET)
    tau = search.cal_loss(runner(hp)["z_A"], y, mask)[1]
    res = {"hp": hp, "tune_loss": val, "tau": tau, "evals": ev, "fixed": sorted(fix), "seconds": round(time.time() - t0)}
    f.write_text(json.dumps(res, indent=1))
    print(tour, name, "tune loss", round(val, 5), "evals", ev, flush=True)
    return res


def do_search(tour):
    A = prep.arrays(P.matches(tour))
    Ah = split_A(A)
    y = A["a_is_w"].astype(float)
    mask = (A["season"] >= search.TUNE[0]) & (A["season"] <= search.TUNE[1])
    rat = json.loads((PROCESSED / "tennis_p3" / f"ratings_{tour}.json").read_text())
    for name in variants():
        search_one(tour, name, A, Ah, y, mask, rat)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def do_eval(tours):
    import os
    global DRY
    DRY = os.environ.get("TEN_DRY") == "1"
    summary, rows = {}, []
    for tour in tours:
        A = prep.arrays(P.matches(tour))
        Ah = split_A(A)
        y = A["a_is_w"].astype(float)
        tune = (A["season"] >= 2014) & (A["season"] <= 2023)
        val = (A["season"] >= 2021) & (A["season"] <= 2023)
        test = (A["season"] >= 2024) if not DRY else val
        rat = json.loads((PROCESSED / "tennis_p3" / f"ratings_{tour}.json").read_text())
        cfg = {"dyn_full": {"hp": rat["dyn"]["hp"], "evals": rat["dyn"]["evals"]},
               "elo_blend": {"hp": rat["elo"]["hp"], "evals": rat["elo"]["evals"]}}
        for v in variants():
            r = json.loads((OUT / f"search_{tour}_{v}.json").read_text())
            cfg[v] = {"hp": r["hp"], "evals": r["evals"]}
        P_, nll = {}, {}
        for name, c in cfg.items():
            runner = runner_for(name, A, Ah)
            o = runner(c["hp"])
            _, tau = search.cal_loss(o["z_A"], y, tune)
            p = np.clip(1 / (1 + np.exp(-tau * o["z_A"])), 1e-6, 1 - 1e-6)
            P_[name] = p
            nll[name] = -np.log(np.where(y == 1, p, 1 - p))
            c["tau"] = float(tau)
        res = {n: {"tune": float(nll[n][tune].mean()), "val": float(nll[n][val].mean()), "test": float(nll[n][test].mean()),
                   "evals": cfg[n]["evals"], "tau": cfg[n]["tau"]} for n in cfg}
        days = pd.to_datetime([pd.Timestamp.fromordinal(int(d)) for d in A["day"]])
        wk = days.to_period("W").astype(str).to_numpy()[test]  # week cluster
        comps = []
        pairs = [("dyn_full", f"{a}__{s}") for a in DYN_IRREL for s in ("cold", "warm")] + \
                [("dyn_full", "elo_blend"), ("dyn_full", "elo_nosurf"), ("dyn_full", "elo_plain"),
                 ("elo_blend", "elo_nosurf"), ("elo_blend", "elo_plain")]
        for a, b in pairs:
            bs = M.paired_bootstrap(nll[a][test] - nll[b][test], wk, n_boot=2000)
            comps.append({"a": a, "b": b, **bs})
        prim = [c for c in comps if (c["a"], c["b"]) in
                [("dyn_full", f"{x}__cold") for x in DYN_IRREL] + [("dyn_full", "elo_blend")]]
        # registered family: 4 ablations (cold start) + dyn vs elo_blend per tour; Holm over both tours below
        summary[tour] = {"res": res, "comparisons": comps, "n_test": int(test.sum()), "n_by_season_test": {
            int(s): int((A["season"][test] == s).sum()) for s in np.unique(A["season"][test])},
            "variant_evals": {n: cfg[n]["evals"] for n in cfg}}
        rows.append((tour, A, y, P_, test, val, days, cfg, prim))
    allp = [c for t in tours for c in summary[t]["comparisons"] if (c["a"] == "dyn_full" and (c["b"].endswith("__cold") or c["b"] == "elo_blend"))]
    adj = holm(np.array([c["p"] for c in allp]))
    for c, a in zip(allp, adj):
        c["holm_p"] = float(a)
        c["family_m"] = len(allp)
    if DRY:
        print("DRY RUN (validation instead of test); nothing saved")
        print(json.dumps({t: summary[t]["res"] for t in tours}, indent=1))
        return
    (OUT / "ablation_summary.json").write_text(json.dumps(summary, indent=1))
    for (tour, A, y, P_, test, val, days, cfg, prim), eid in zip(rows, ("TEN-E27", "TEN-E28")):
        keep = val | test
        out = pd.DataFrame({"event_id": f"{tour}-" + pd.Series(np.arange(len(y))).astype(str)[keep].to_numpy(),
                            "event_time": days[keep], "season": A["season"][keep],
                            "split": np.where(test[keep], "test", "val"), "y": y[keep]})
        for n, p in P_.items():
            out[f"p__{n}"] = p[keep]
        n_var = int(sum(c["evals"] for c in cfg.values()))
        desc = {n: ("Phase III dynamic filter (frozen tuned optimum)" if n == "dyn_full" else
                    "Phase III tuned Elo with overall+surface blend (frozen)" if n == "elo_blend" else f"ablation/baseline {n}")
                for n in P_}
        st = summary[tour]["res"]
        experiment.save({
            "id": eid, "phase": 4, "agent": "apex-tennis", "sport": "tennis",
            "title": f"{tour.upper()} dynamic-filter component ablations and stronger Elo baselines (same tuning budget)",
            "hypothesis_ids": ["TEN-H17"], "task": "binary",
            "dataset": {"sources": ["TennisMyLife match CSVs 2000-2026 (non-commercial research)"], "n_train": int(((A['season'] >= 2014) & (A['season'] <= 2023)).sum()),
                        "n_val": int(val.sum()), "n_test": int(test.sum()), "train_period": "tuning window 2014-2023",
                        "val_period": "2021-2023", "test_period": "2024-2026 (SEEN in Phase III)"},
            "models": {n: {"description": desc[n], "params": cfg[n]["hp"], "complexity": "medium"} for n in P_},
            "baseline": "elo_blend", "primary": "dyn_full",
            "ablations": [{"removed": a, "model": f"{a}__cold", "note": "cold start, 220 evals"} for a in DYN_IRREL],
            "status": "Inconclusive" if True else "", "n_variants_tried": n_var,
            "selection_data": "2014-2023 stand-alone calibrated log loss only",
            "interpretation": "See research/reports/mlb_tennis_phase4.md; status set by the report from the pre-registered rule.",
            "weaknesses": "Test seasons seen in Phase III. Stand-alone calibrated log loss only. Cold/warm 220-evaluation coordinate searches may sit in local optima.",
            "next_action": "Independent audit.",
            "run_command": "uv run python -m apex.resources run --name ten_p4 -- uv run python -m labs.tennis.phase4.ablate4 search --tour atp; ... eval"},
            out)
    print(json.dumps({t: summary[t]["res"] for t in tours}, indent=1))
    for t in tours:
        for c in summary[t]["comparisons"]:
            print(t, c["a"], "-", c["b"], round(c["mean"], 5), [round(x, 5) for x in c["ci95"]], c.get("holm_p"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--tour")
    a = ap.parse_args()
    if a.stage == "search":
        do_search(a.tour)
    else:
        do_eval(["atp", "wta"])
