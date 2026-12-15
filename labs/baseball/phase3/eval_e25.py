"""Score the frozen MLB-E25 variants on test (once), bootstrap, calibration, save the experiment."""
import json

import numpy as np
import pandas as pd

from apex import experiment, metrics as M
from labs.baseball.phase2 import data as D
from labs.baseball.phase3 import dynpa as Y
from labs.baseball.phase3.run_e25 import VARIANTS, W

MIN_VS_MULTINOM, MIN_VS_LOG5, MIN_PHYS = -0.0035, -0.005, -0.0005
SAVE = ["log5", "multinom", "dyn_full", "no_statcast", "static", "onesided"]


def pick(pmf_col, ids):
    return np.stack(pmf_col.to_numpy()).astype(np.float64)


def main():
    pa = Y.prep()
    split = D.split_of(pa.season)
    keep = split != "train"
    sub = pa[keep].reset_index(drop=True)
    sp = split[keep]
    ok = np.isin(sp, ["val", "test"])
    sub, sp = sub[ok].reset_index(drop=True), sp[ok]
    y = sub.cls.to_numpy()
    P = {}
    for name in VARIANTS:
        P[name] = np.load(W / f"P_{name}.npy")[ok]
    meta21, e21 = experiment.load("MLB-E21")
    e21 = e21.set_index("event_id").reindex(sub.event_id)
    assert e21.y.notna().all() and (e21.y.to_numpy() == y).all(), "E21 rows differ"
    for n in ("log5", "multinom", "league"):
        P[n] = np.stack(e21[f"pmf__{n}"].to_numpy()).astype(np.float64)
    ll = {n: -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)) for n, p in P.items()}
    te = sp == "test"
    res = {"n_test": int(te.sum()), "n_val": int((sp == "val").sum()), "score": {}, "delta": {}}
    for n in ll:
        res["score"][n] = {"val": float(ll[n][sp == "val"].mean()), "test": float(ll[n][te].mean())}
    clusters = {"date": sub.date.to_numpy()[te], "game": sub.gid.to_numpy()[te], "batter": sub.batter.to_numpy()[te],
                "pitcher": sub.pitcher.to_numpy()[te]}

    def delta(a, b):
        d = ll[a][te] - ll[b][te]
        bs = {k: M.paired_bootstrap(d, v, n_boot=1000) for k, v in clusters.items()}
        w = max(bs.values(), key=lambda r: r["ci95"][1] - r["ci95"][0])
        by = {int(s): float(d[sub.season.to_numpy()[te] == s].mean()) for s in (2024, 2025, 2026)}
        return {"mean": w["mean"], "ci95": w["ci95"], "p": w["p"], "by_cluster": {k: v["ci95"] for k, v in bs.items()},
                "by_season": by}

    for a, b in (("dyn_full", "multinom"), ("dyn_full", "log5"), ("multinom", "log5")):
        res["delta"][f"{a}-{b}"] = delta(a, b)
    for n in VARIANTS:
        if n != "dyn_full":
            res["delta"][f"dyn_full-{n}"] = delta("dyn_full", n)  # negative: component helps
    d = res["delta"]["dyn_full-multinom"]
    res["status_rule"] = {"vs_multinom_min": MIN_VS_MULTINOM, "clears": bool(d["ci95"][1] < 0 and d["mean"] <= MIN_VS_MULTINOM),
                          "vs_log5_min": MIN_VS_LOG5,
                          "clears_log5": bool(res["delta"]["dyn_full-log5"]["ci95"][1] < 0
                                              and res["delta"]["dyn_full-log5"]["mean"] <= MIN_VS_LOG5),
                          "physics_vs_parkfactor": res["delta"]["dyn_full-env_parkfactor"]["mean"], "physics_min": MIN_PHYS}
    cal = {}
    for c_, nm in ((1, "K"), (2, "BB"), (6, "HR")):
        for mname in ("dyn_full", "multinom", "log5"):
            p = P[mname][te][:, c_]
            q = pd.qcut(p, 10, duplicates="drop")
            g = pd.DataFrame({"p": p, "o": (y[te] == c_)}).groupby(q, observed=True).mean()
            cal[f"{nm}_{mname}"] = {"mean_p": g.p.round(4).tolist(), "freq": g.o.round(4).tolist(),
                                    "ece": float(np.abs(g.p - g.o).mean())}
    res["calibration"] = cal
    json.dump(res, open(W / "e25_results.json", "w"), indent=1, default=float)
    hp = json.load(open(W / "hp.json"))
    status = "Preliminary" if res["status_rule"]["clears"] else ("Rejected" if d["mean"] >= 0 else "Inconclusive")
    out = pd.DataFrame({"event_id": sub.event_id, "event_time": pd.to_datetime(sub.date.astype(str)), "season": sub.season,
                        "split": sp, "y": y.astype(float)})
    for n in SAVE:
        out[f"pmf__{n}"] = list((P[n] / P[n].sum(1, keepdims=True)).astype("float32"))
    desc = {"log5": "Phase II tuned shrunk log5 (E21)", "multinom": "Phase II multinomial logit + Statcast (E21)",
            "dyn_full": "dynamic opponent-adjusted hierarchical multinomial, physics carry index, Statcast",
            "no_statcast": "ablation", "static": "ablation: no drift", "onesided": "ablation: no opponent adjustment"}
    experiment.save({
        "id": "MLB-E25", "phase": 3, "agent": "apex-baseball", "sport": "mlb",
        "title": "PA outcomes: dynamic hierarchical multinomial (state space, opponent-adjusted, physics) vs Phase II",
        "hypothesis_ids": ["MLB-H24", "MLB-H25"], "task": "count",
        "dataset": {"sources": ["Retrosheet", "Statcast", "Chadwick register", "MLB park dimensions"],
                    "n_train": int(Y.prep().pipe(lambda p: (D.split_of(p.season) == "train").sum())),
                    "n_val": res["n_val"], "n_test": res["n_test"], "train_period": "2016-2021",
                    "val_period": "2022-2023", "test_period": "2024-2026 (previously examined)"},
        "models": {n: {"description": desc[n], "params": hp if n == "dyn_full" else {}, "complexity": "medium"} for n in SAVE},
        "baseline": "log5", "primary": "dyn_full",
        "ablations": [{"removed": "statcast", "model": "no_statcast", "note": ""},
                      {"removed": "drift", "model": "static", "note": ""},
                      {"removed": "opponent adjustment", "model": "onesided", "note": ""}],
        "status": status, "n_variants_tried": hp["n_variants_tried"] + len(VARIANTS),
        "selection_data": "validation 2022-2023 only",
        "interpretation": "Multiclass log score per PA; class order arbitrary so scorer CRPS is indicative only.",
        "weaknesses": "Test seasons previously examined. In-game state (tto, pitch count) and observed weather used. Day-batched "
                      "diagonal filter. Statcast-derived inputs shared with Phase II baseline.",
        "next_action": "See research/reports/baseball_phase3.md",
        "run_command": "uv run python -m labs.baseball.phase3.run_e25 tune; ... fit; python -m labs.baseball.phase3.eval_e25"}, out)
    print(json.dumps({k: res[k] for k in ("score", "status_rule")}, indent=1, default=float))
    for k, v in res["delta"].items():
        print(k, round(v["mean"], 5), [round(x, 5) for x in v["ci95"]])


if __name__ == "__main__":
    main()
