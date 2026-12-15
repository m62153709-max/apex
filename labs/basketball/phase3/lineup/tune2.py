"""Stage-wise tuning of BPM-prior RAPM (M2) and Kalman/dynamic RAPM (M3) on the stint-level validation holdout (2021-10..2024-07).
Appends to rapm_tuning.json; writes rapm_choice.json (selected hyper-parameters)."""
import json
import pickle
import time

import numpy as np

from labs.basketball.phase3.lineup import rapm as R
from labs.basketball.phase3.lineup.tune import VAL, LOG
from labs.basketball.phase3.lineup.stints import OUT

CH = OUT / "rapm_choice.json"


def main():
    D = R.Data(pickle.load(open(OUT / "obs_monthly.pkl", "rb")))
    box = R.Box(pickle.load(open(OUT / "boxfeat.pkl", "rb")), D)
    res = json.loads(LOG.read_text())
    null = res["null"]
    ridge = {k: v for k, v in res.items() if k.startswith("ridge|")}
    best = min(ridge, key=ridge.get)
    hl = None if "hl=None" in best else int(best.split("hl=")[1].split("|")[0])
    lam = int(best.split("lam=")[1])
    choice = {"ridge": {"lam": lam, "hl": hl, "loss": ridge[best]}}
    print("ridge best", best, ridge[best], flush=True)
    only = set(VAL)

    def log(key, v, t):
        res[key] = v
        print(key, round(v, 3), "gain %.3f%%" % (100 * (1 - v / null)), round(time.time() - t), "s", flush=True)
        LOG.write_text(json.dumps(res, indent=1))

    # M2
    bestb = None
    for lam2 in (lam / 3, lam, lam * 3, lam * 10):
        t = time.time()
        k_ = f"bpm|lam1={lam}|lam2={lam2:g}"
        if k_ in res:
            v = res[k_]
        else:
            path, pri = R.bpm_prior_path(D, box, lam, lam2, hl, only=only)
            v = R.hold_loss(D, path, VAL)
            log(k_, v, t)
        if bestb is None or v < bestb[0]:
            bestb = (v, lam2)
    choice["bpm"] = {"lam1": lam, "lam2": bestb[1], "hl": hl, "loss": bestb[0]}
    # M3 Kalman, staged coordinate search
    base = dict(tau0=1.2, q_month=0.01, q_season=0.2, drift=0.0, kappa=0.0)
    sig = float(np.sqrt(D.sigma2))

    def run(**kw):
        p = {**base, **kw}
        t = time.time()
        k_ = "kalman|" + "|".join(f"{k}={p[k]}" for k in base) + ("|bpmnew" if kw.get("prior_path") else "")
        if k_ in res:
            return res[k_]
        path, _ = R.kalman_path(D, box, p["tau0"], p["q_month"], p["q_season"], p["drift"], p["kappa"],
                                prior_path=kw.get("prior_path"), until=VAL[-1])
        v = R.hold_loss(D, path, VAL)
        log("kalman|" + "|".join(f"{k}={p[k]}" for k in base) + ("|bpmnew" if kw.get("prior_path") else ""), v, t)
        return v
    cur = run()
    for name, grid in (("tau0", [0.8, 1.2, 1.8, 2.6, 3.6]), ("q_month", [0.003, 0.03, 0.1]), ("q_season", [0.01, 0.05, 0.6, 1.5])):
        for g in grid:
            v = run(**{name: g})
            if v < cur:
                cur, base[name] = v, g
    for g in (-0.5, 0.5):
        v = run(drift=g)
        if v < cur:
            cur, base["drift"] = v, g
    for g in (2.0, 8.0):
        v = run(kappa=g)
        if v < cur:
            cur, base["kappa"] = v, g
    k0 = run(drift=0.0, kappa=0.0)       # ablation reference with chosen scales, no aging / injury-return
    # new players enter with the BPM-prior mean (path computed once for all months up to val end)
    bp, pri = R.bpm_prior_path(D, box, lam, bestb[1], hl, only=set(R.months_of({"2018-11": 1, "2024-07": 1})))
    vb = run(prior_path=pri)
    choice["kalman"] = {**base, "loss": cur, "loss_no_age_no_return": k0, "loss_bpm_new": vb}
    CH.write_text(json.dumps(choice, indent=1))
    print(json.dumps(choice, indent=1))


if __name__ == "__main__":
    main()
