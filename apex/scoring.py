"""Central scorer: recompute every metric from saved predictions. `python -m apex.scoring` builds the leaderboard."""
import json
import numpy as np
import pandas as pd
from . import experiment, metrics as M, AUDITS, EXPORT, ROOT

def _score_binary(y, p):
    return {"n": int(len(y)), "brier": M.brier(y, p), "log_loss": M.log_loss(y, p),
            "accuracy": M.accuracy(y, p), "ece": M.ece(y, p)}

def _score_cont(y, mu, sigma):
    out = {"n": int(len(y)), "mae": float(np.mean(np.abs(y - mu))), "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
           "bias": float(np.mean(mu - y))}
    if sigma is not None:
        out["crps"] = float(np.mean(M.crps_gaussian_each(y, mu, sigma)))
        for lvl, z in ((50, 0.67449), (80, 1.28155), (95, 1.95996)):
            out[f"coverage{lvl}"] = float(np.mean(np.abs(y - mu) <= z * sigma))
    return out

def _arr(col): return np.stack(col.to_numpy()).astype(float)

def _score(task, d, name, levels):
    """Return (summary, per-row loss, calibration or None) for one model."""
    y = d["y"].to_numpy(float)
    if task == "binary":
        p = d["p__" + name].to_numpy(float)
        return _score_binary(y, p), M.log_loss_each(y, p), M.calibration_bins(y, p)
    if task == "count":
        crps, logs, mean, cover = M.pmf_scores(y, _arr(d["pmf__" + name]))
        out = {"n": int(len(y)), "crps": float(crps.mean()), "log_score": float(logs.mean()),
               "mae": float(np.mean(np.abs(y - mean))), "bias": float(np.mean(mean - y)),
               **{f"coverage{k}": float(v.mean()) for k, v in cover.items()}}
        return out, crps, None
    if task == "quantile":
        q = _arr(d["q__" + name])
        crps = M.quantile_crps_each(y, q, np.asarray(levels))
        at = lambda a: q[:, int(np.argmin(np.abs(np.asarray(levels) - a)))]
        out = {"n": int(len(y)), "crps": float(crps.mean()), "mae": float(np.mean(np.abs(y - at(.5)))),
               "bias": float(np.mean(at(.5) - y))}
        for k, lo, hi in ((50, .25, .75), (80, .1, .9), (95, .025, .975)):
            out[f"coverage{k}"] = float(np.mean((y >= at(lo)) & (y <= at(hi))))
        return out, crps, None
    mu = d["mu__" + name].to_numpy(float)
    s = d[f"sigma__{name}"].to_numpy(float) if f"sigma__{name}" in d else None
    loss = M.crps_gaussian_each(y, mu, s) if s is not None else np.abs(y - mu)
    return _score_cont(y, mu, s), loss, None

def score(exp_id: str) -> dict:
    meta, df = experiment.load(exp_id)
    task = meta["task"]
    prefix = experiment.PREFIX[task]
    names = [c[len(prefix):] for c in df.columns if c.startswith(prefix)]
    base, prim, levels = meta["baseline"], meta["primary"], meta.get("quantile_levels")
    out = {"id": exp_id, "splits": {}}
    for split, d in df.groupby("split"):
        t = pd.to_datetime(d["event_time"], utc=True)
        days = t.dt.strftime("%Y-%m-%d").to_numpy()
        weeks = t.dt.strftime("%G-%V").to_numpy()
        res = {"models": {}, "vs_baseline": {}, "by_season": {}, "calibration": {}}
        sigma_mode = task == "continuous" and f"sigma__{base}" in d
        losses = {}
        for n in names:
            summary, loss, cal = _score(task, d, n, levels)
            res["models"][n] = summary
            if cal is not None:
                res["calibration"][n] = cal
            if task != "continuous" or (f"sigma__{n}" in d) == sigma_mode:  # never compare MAE with CRPS
                losses[n] = loss
        for n, loss in losses.items():
            if n != base:  # negative = better than baseline
                cmp = M.paired_bootstrap(loss - losses[base], days)
                cmp["ci95_week"] = M.paired_bootstrap(loss - losses[base], weeks)["ci95"]
                res["vs_baseline"][n] = cmp
        for season, g in d.groupby("season"):
            res["by_season"][str(season)] = {n: _score(task, g, n, levels)[0] for n in names}
        res["loss_metric"] = {"binary": "log_loss", "count": "crps", "quantile": "crps"}.get(
            task, "crps" if sigma_mode else "mae")
        out["splits"][split] = res
    return out

def audit_record(exp_id: str):
    f = AUDITS / f"{exp_id}.json"
    return json.loads(f.read_text()) if f.exists() else None

def build_leaderboard() -> list:
    EXPORT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in experiment.all_ids():
        meta, _ = experiment.load(i)
        sc = score(i)
        audit = audit_record(i)
        t = sc["splits"].get("test")
        rows.append({**{k: meta[k] for k in ("id", "agent", "sport", "title", "task", "baseline", "primary",
                                               "hypothesis_ids", "interpretation", "weaknesses", "next_action")},
                     "status": audit["status"] if audit else meta["status"], "phase": meta.get("phase", 1),
                     "audit": audit, "dataset": meta["dataset"], "models": meta["models"],
                     "ablations": meta.get("ablations"), "scores": sc["splits"],
                     "baseline_test": t and t["models"][meta["baseline"]],
                     "primary_test": t and t["models"][meta["primary"]],
                     "delta_test": t and t["vs_baseline"].get(meta["primary"])})
    (EXPORT / "leaderboard.json").write_text(json.dumps(rows, indent=1, default=str))
    md = ["# Research leaderboard", "", "Generated by `python -m apex.scoring` from saved predictions. Do not edit.",
          "Δ = primary minus baseline loss on the chronological test split (negative is better), 95% date-clustered bootstrap CI.", "",
          "| ID | Sport | Experiment | n test | Loss | Baseline | Primary | Δ [95% CI] | ECE/Cov80 | Status |", "|---|---|---|--:|---|--:|--:|---|--:|---|"]
    for r in rows:
        b, p, d = r["baseline_test"], r["primary_test"], r["delta_test"]
        if not p:
            continue
        m = r["scores"]["test"]["loss_metric"]
        cal = p.get("ece", p.get("coverage80"))
        ds = f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else "—"
        md.append(f"| {r['id']} | {r['sport']} | {r['title']} | {p['n']:,} | {m} | {b[m]:.4f} | {p[m]:.4f} | {ds} | "
                  f"{'—' if cal is None else f'{cal:.3f}'} | {r['status']} |")
    (ROOT / "research" / "LEADERBOARD.md").write_text("\n".join(md) + "\n")
    return rows

if __name__ == "__main__":
    print(f"scored {len(build_leaderboard())} experiments -> research/LEADERBOARD.md")
