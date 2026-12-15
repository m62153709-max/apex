"""Auditor: re-tune the NCAAM Elo baseline with WIDER bounds (author grid edges: hca lower bound 20, f_n lower bound 0) and a
different seed, same objective (rolling-origin log loss 2017-2022, seasons <= 2022 only), then score on test with the author's
head and compare with kf_G0. `OMP_NUM_THREADS=1 uv run python -m labs.audit.phase3_bb.indep_elo`"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from labs.basketball.phase3.ncaam import data as D, tune, signals as S, stage, elo2
from labs.audit.stats import cluster_test

WIDE = {"k": ("l", 5, 120), "k0": ("u", 0, 300), "hca": ("u", 0, 150), "f_n": ("u", 0, 1.5), "carry": ("u", 0.2, 0.99),
        "new": ("u", 0, 400), "cap": ("u", 8, 90), "beta": ("u", 0.2, 1.6), "c0": ("u", 0, 20), "kn": ("u", 0.3, 3.0)}


def main(rounds=6):
    rng = np.random.default_rng(777)
    best = S.best("elo")
    t0 = time.time()
    trials = [{"params": best, "obj": tune.eval_elo(best)}]
    print("author best obj", trials[0]["obj"], "sec/eval", time.time() - t0, flush=True)
    for _ in range(12):
        c = tune.draw(WIDE, rng)
        trials.append({"params": c, "obj": tune.eval_elo(c)})
    for r in range(rounds):
        b = min(trials, key=lambda t: t["obj"])["params"]
        for _ in range(12):
            c = tune.perturb(WIDE, b, rng, 0.25 if r < rounds // 2 else 0.08)
            trials.append({"params": c, "obj": tune.eval_elo(c)})
        print("round", r, min(t["obj"] for t in trials), flush=True)
    b = min(trials, key=lambda t: t["obj"])
    Path("labs/audit/phase3_bb/indep_elo_trials.json").write_text(json.dumps(trials, indent=1))
    print("best", b, len(trials))
    g = D.games()
    sig = S.build("elo", params=b["params"], tag="audit_elo", g=g) if False else None
    r = elo2.run(g, b["params"])
    keep = g[["gid", "game_id", "season", "date_et", "neutral_i", "conf", "completed", "eligible", "margin", "y"]].join(r)
    keep["mu"] = keep.elo / 25.0
    keep["v"] = 0.0
    d, out = stage.eval_heads(keep, ["G0"], [2023, 2024, 2025, 2026, 2027])
    mine = pd.DataFrame({"event_id": d.loc[out["G0"].index, "game_id"].astype(int).astype(str).to_numpy(), "p_elo_audit": out["G0"].p.to_numpy()})
    w = pd.read_parquet(D.P3 / "win_preds.parquet")
    w = w[w.season >= 2023].merge(mine, on="event_id")
    y = w.y.to_numpy(float)
    ll = lambda p: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    day = pd.to_datetime(w.event_time, utc=True).dt.strftime("%Y-%m-%d")
    res = {"n": len(w), "best_params": b["params"], "val_obj": b["obj"], "author_val_obj": trials[0]["obj"],
           "test_logloss": {c: float(ll(w[c].to_numpy(float)).mean()) for c in ["p_elo_audit", "p__elo_tuned_G0", "p__kf_G0", "p__phase1_logit_full"]}}
    for c in ["p__kf_G0"]:
        res["kf_minus_audit_elo"] = cluster_test(ll(w[c].to_numpy(float)) - ll(w.p_elo_audit.to_numpy(float)), day, 4000)
    res["audit_elo_minus_author_elo"] = cluster_test(ll(w.p_elo_audit.to_numpy(float)) - ll(w.p__elo_tuned_G0.to_numpy(float)), day, 4000)
    print(res)
    Path("labs/audit/phase3_bb/indep_elo.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
