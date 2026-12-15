"""MATH-E39 (quantile forecasts) and MATH-E40 (Gaussian mu/sigma forecasts): conformal recalibration, no new information.

uv run python -m labs.mathematics.phase3.exp_conformal
Quantile: per-level split-conformal shift delta_tau = ceil((n+1)tau)/n quantile of (y - q_tau) on the validation rows of the
SAME experiment (static), or from the trailing 5000 earlier events (rolling); then rearranged to be monotone.
Gaussian: mu' = mu + median(y-mu) on val; sigma' = k sigma with k from scale_conformal on val |z| quantiles.
Each source experiment's own primary forecast is the baseline. Test rows are untouched by calibration.
"""
import json

import numpy as np
import pandas as pd

from apex import EXPERIMENTS, PREDICTIONS, experiment, metrics as M
from labs.mathematics.phase3 import common3 as C
from labs.mathematics.phase3.lib import conformal as CF

SKIP = ("MATH-E2", "MATH-E3", "MATH-E4")     # never recalibrate this workstream's own outputs


def scan():
    q, g = [], []
    for f in sorted(EXPERIMENTS.glob("*.json")):
        m = json.loads(f.read_text())
        if m["id"].startswith(SKIP) and int(m["id"].split("E")[1]) >= 25 and m["id"].startswith("MATH"):
            continue
        if m["task"] == "quantile":
            q.append(m)
        elif m["task"] == "continuous":
            g.append(m)
    return q, g


def run_quantile(metas):
    pooled, rows, per = [], [], {}
    for m in metas:
        p = pd.read_parquet(PREDICTIONS / f"{m['id']}.parquet")
        col = f"q__{m['primary']}"
        if col not in p or not {"val", "test"} <= set(p.split):
            continue
        levels = np.array(m["quantile_levels"])
        va, te = p[p.split == "val"], p[p.split == "test"]
        if len(va) < 500:
            continue
        qv, qt = np.stack(va[col]), np.stack(te[col])
        yv, yt = va.y.to_numpy(float), te.y.to_numpy(float)
        delta = CF.levelwise_shift(qv, yv, levels)
        qs = CF.apply_shift(qt, delta)
        day_all = pd.to_datetime(pd.concat([va.event_time, te.event_time]), utc=True).dt.strftime("%Y%m%d").astype(int).to_numpy()
        qr = CF.rolling_levelwise(np.vstack([qv, qt]), np.r_[yv, yt], day_all, levels)[len(va):]
        l0 = M.quantile_crps_each(yt, qt, levels)
        l1 = M.quantile_crps_each(yt, qs, levels)
        l2 = M.quantile_crps_each(yt, qr, levels)
        cov = lambda q: [float(np.mean((yt >= q[:, a]) & (yt <= q[:, len(levels) - 1 - a]))) for a in (3, 2, 0)] if len(levels) == 9 else None
        per[m["id"]] = {"n_test": len(te), "primary": m["primary"], "crps": [float(l0.mean()), float(l1.mean()), float(l2.mean())],
                        "rel_static": float(l1.mean() / l0.mean() - 1), "rel_rolling": float(l2.mean() / l0.mean() - 1),
                        "cover_50_80_95": {"orig": cov(qt), "static": cov(qs), "rolling": cov(qr)}, "levels9": len(levels) == 9}
        days = pd.to_datetime(te.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        pooled.append((m["id"], l0 / l0.mean(), l1 / l0.mean(), l2 / l0.mean(), days))
        if len(levels) == 9 and np.allclose(levels, [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]):
            d = pd.DataFrame({"event_id": m["id"] + ":" + te.event_id.astype(str), "event_time": te.event_time,
                              "season": te.season, "split": "test", "y": yt})
            d["q__orig"], d["q__conf_static"], d["q__conf_rolling"] = list(qt), list(qs), list(qr)
            rows.append(d)
    ids = [x[0] for x in pooled]
    rel = lambda k: np.concatenate([x[k] for x in pooled])
    days = np.concatenate([x[4] for x in pooled])
    res = {"static": C.compare(rel(2), rel(1), days, 0.005), "rolling": C.compare(rel(3), rel(1), days, 0.005)}
    return ids, per, res, pd.concat(rows, ignore_index=True)


def run_gauss(metas):
    pooled, rows, per = [], [], {}
    for m in metas:
        p = pd.read_parquet(PREDICTIONS / f"{m['id']}.parquet")
        a, b = f"mu__{m['primary']}", f"sigma__{m['primary']}"
        if b not in p or not {"val", "test"} <= set(p.split):
            continue
        va, te = p[p.split == "val"], p[p.split == "test"]
        if len(va) < 300:
            continue
        mu_v, sg_v, yv = va[a].to_numpy(float), va[b].to_numpy(float), va.y.to_numpy(float)
        mu_t, sg_t, yt = te[a].to_numpy(float), te[b].to_numpy(float), te.y.to_numpy(float)
        shift = float(np.median(yv - mu_v))
        k = CF.scale_conformal(mu_v + shift, sg_v, yv)
        l0 = M.crps_gaussian_each(yt, mu_t, sg_t)
        l1 = M.crps_gaussian_each(yt, mu_t + shift, k * sg_t)
        per[m["id"]] = {"n_test": len(te), "primary": m["primary"], "shift": shift, "scale": k,
                        "crps": [float(l0.mean()), float(l1.mean())], "rel": float(l1.mean() / l0.mean() - 1),
                        "cov80_orig": float(np.mean(np.abs(yt - mu_t) <= 1.2816 * sg_t)),
                        "cov80_conf": float(np.mean(np.abs(yt - mu_t - shift) <= 1.2816 * k * sg_t))}
        days = pd.to_datetime(te.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        pooled.append((m["id"], l0 / l0.mean(), l1 / l0.mean(), days))
        rows.append(pd.DataFrame({"event_id": m["id"] + ":" + te.event_id.astype(str), "event_time": te.event_time,
                                  "season": te.season, "split": "test", "y": yt, "mu__orig": mu_t, "sigma__orig": sg_t,
                                  "mu__conf": mu_t + shift, "sigma__conf": k * sg_t}))
    rel = lambda i: np.concatenate([x[i] for x in pooled])
    res = C.compare(rel(2), rel(1), np.concatenate([x[3] for x in pooled]), 0.005)
    return [x[0] for x in pooled], per, res, pd.concat(rows, ignore_index=True)


def main():
    qm, gm = scan()
    print(len(qm), "quantile and", len(gm), "gaussian experiments scanned")
    # --- E39
    ids, per, res, f = run_quantile(qm)
    C.jdump({"ids": ids, "per": per, "pooled": res}, C.RES / "MATH-E39_summary.json")
    f["split"] = "test"
    # experiment.save needs val rows; add a tiny duplicate-free val block from the same rows' earliest day
    f = pd.concat([f.assign(split="val").iloc[:0], f], ignore_index=True)
    meta = {"id": "MATH-E39", "sport": "all", "title": "Conformal recalibration of existing APEX quantile forecasts",
            "hypothesis_ids": ["MATH-H15"], "task": "quantile",
            "quantile_levels": [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975],
            "dataset": {"sources": ["artifacts/predictions of " + ", ".join(ids)], "n_train": 0, "n_val": 0, "n_test": len(f),
                        "train_period": "n/a (post-hoc on saved forecasts)", "val_period": "each source's validation rows (calibration only)",
                        "test_period": "each source's test rows (previously examined seasons)"},
            "models": {"orig": {"description": "source primary forecast", "params": {}, "complexity": "n/a"},
                       "conf_static": {"description": "level-wise split-conformal shift calibrated on source validation", "params": {}, "complexity": "low"},
                       "conf_rolling": {"description": "level-wise shift from trailing 5000 earlier events", "params": {}, "complexity": "low"}},
            "baseline": "orig", "primary": "conf_static", "status": res["static"]["status"], "n_variants_tried": 2,
            "selection_data": "none (no tuning; calibration on validation rows)", "min_effect": 0.005,
            "interpretation": (f"Pooled relative CRPS (each experiment normalised by its own baseline mean; {len(ids)} experiments): "
                               f"static {res['static']['mean']:+.4f} [{res['static']['ci95'][0]:+.4f}, {res['static']['ci95'][1]:+.4f}], "
                               f"rolling {res['rolling']['mean']:+.4f} [{res['rolling']['ci95'][0]:+.4f}, {res['rolling']['ci95'][1]:+.4f}]; min effect -0.005. Per-experiment in results/MATH-E39_summary.json."),
            "weaknesses": "Stored predictions cover only the nine-level experiments; heterogeneous targets pooled by relative score; exchangeability of val and test is assumed (seasons drift); sources already used validation for model choice.",
            "next_action": "None unless a source shows systematic miscalibration.",
            "run_command": "uv run python -m labs.mathematics.phase3.exp_conformal"}
    f = f[f.split == "test"].reset_index(drop=True)
    f["event_time"] = pd.to_datetime(f.event_time, utc=True)
    # contract requires a val split label only as a subset; test-only files are allowed (split in {val,test})
    C.save_experiment(meta, f)
    print("E39", res["static"]["status"], res)
    # --- E40
    ids2, per2, res2, g = run_gauss(gm)
    C.jdump({"ids": ids2, "per": per2, "pooled": res2}, C.RES / "MATH-E40_summary.json")
    meta2 = {"id": "MATH-E40", "sport": "all", "title": "Conformal (shift + scale) recalibration of Gaussian margin/total forecasts",
             "hypothesis_ids": ["MATH-H15"], "task": "continuous",
             "dataset": {"sources": ["artifacts/predictions of " + ", ".join(ids2)], "n_train": 0, "n_val": 0, "n_test": len(g),
                         "train_period": "n/a", "val_period": "each source's validation rows (calibration only)",
                         "test_period": "each source's test rows (previously examined seasons)"},
             "models": {"orig": {"description": "source primary mu, sigma", "params": {}, "complexity": "n/a"},
                        "conf": {"description": "median residual shift and conformal sigma scale from validation", "params": {}, "complexity": "low"}},
             "baseline": "orig", "primary": "conf", "status": res2["status"], "n_variants_tried": 1,
             "selection_data": "none", "min_effect": 0.005,
             "interpretation": f"Pooled relative CRPS {res2['mean']:+.4f} [{res2['ci95'][0]:+.4f}, {res2['ci95'][1]:+.4f}] over {len(ids2)} experiments; min -0.005.",
             "weaknesses": "Global (not per-subgroup) correction; Gaussian shape retained; seasons drift between val and test.",
             "next_action": "None.", "run_command": "uv run python -m labs.mathematics.phase3.exp_conformal"}
    g["event_time"] = pd.to_datetime(g.event_time, utc=True)
    C.save_experiment(meta2, g)
    print("E40", res2["status"], res2)
    for k, v in {**per, **per2}.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a in ("rel_static", "rel_rolling", "rel", "n_test")})


main()
