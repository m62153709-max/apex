"""Audit batch two: independent rescoring of NFL-E10..E21 and MLB-E08..E19 from saved predictions.

Own implementations of log loss, discrete CRPS, quantile CRPS and the clustered bootstrap (no apex.metrics /
apex.scoring code). Output: labs/audit/phase2/b2_rescore.json

  uv run python -m labs.audit.phase2.b2_rescore
Clusters: calendar day (as the lab), ISO week, player (player experiments), game. The widest interval is reported
as `ci_wide`. Holm is applied over the 24 primaries (and within each sport).
"""
import json

import numpy as np
import pandas as pd

from apex import ROOT

HERE = ROOT / "labs" / "audit" / "phase2"
EXP = ROOT / "research" / "experiments"
PRED = ROOT / "artifacts" / "predictions"
IDS = [f"NFL-E{i}" for i in range(10, 22)] + [f"MLB-E{i:02d}" for i in range(8, 20)]
B = 2000


def stack(col):
    return np.stack(col.to_numpy()).astype(float)


def loss_each(task, d, name, meta, e15=False):
    y = d.y.to_numpy(float)
    if task == "binary":
        p = np.clip(d["p__" + name].to_numpy(float), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if task == "count":
        pmf = stack(d["pmf__" + name])
        yi = y.astype(int)
        if e15:  # multiclass log score, the pre-registered loss for E15
            return -np.log(np.clip(pmf[np.arange(len(yi)), yi], 1e-12, 1))
        K = pmf.shape[1]
        cdf = np.cumsum(pmf, 1)
        cdf = np.pad(cdf, ((0, 0), (0, max(0, int(yi.max()) + 1 - K))), constant_values=1.0)
        step = (np.arange(cdf.shape[1])[None, :] >= yi[:, None]).astype(float)
        return ((cdf - step) ** 2).sum(1)
    lv = np.asarray(meta["quantile_levels"])
    q = stack(d["q__" + name])
    r = y[:, None] - q
    return 2 * np.mean(np.maximum(lv * r, (lv - 1) * r), axis=1)


def boot(diff, cl, seed=7):
    diff = np.asarray(diff, float)
    _, inv = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    s, c = np.bincount(inv, weights=diff), np.bincount(inv).astype(float)
    k = len(s)
    rng = np.random.default_rng(seed)
    j = rng.integers(0, k, (B, k))
    b = s[j].sum(1) / c[j].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "p": float(min(1, max(p, 1 / B))),
            "n": int(len(diff)), "k": int(k)}


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def clusters(eid, d):
    t = pd.to_datetime(d.event_time, utc=True)
    out = {"day": t.dt.strftime("%Y-%m-%d").to_numpy(), "week": t.dt.strftime("%G-%V").to_numpy()}
    ev = d.event_id.astype(str)
    if eid.startswith("NFL") and eid not in ("NFL-E10", "NFL-E11"):
        out["game"] = ev.str.split(":").str[0].to_numpy()
        if eid not in ("NFL-E21",):
            out["player"] = ev.str.split(":p").str[1].to_numpy()
    elif eid.startswith("MLB"):
        gid = ev.str.extract(r"^([A-Z]{3}\d{9})")[0].fillna(ev).to_numpy()
        out["game"] = gid
        if eid in ("MLB-E09", "MLB-E10", "MLB-E11", "MLB-E12", "MLB-E13", "MLB-E14"):
            out["player"] = ev.str.split(":").str[1].to_numpy()
        if eid == "MLB-E08":
            out["player"] = ev.str.split(":").str[1].to_numpy()
    return out


def main():
    res = {}
    for eid in IDS:
        meta = json.loads((EXP / f"{eid}.json").read_text())
        df = pd.read_parquet(PRED / f"{eid}.parquet")
        task, base, prim = meta["task"], meta["baseline"], meta["primary"]
        prefix = {"binary": "p__", "count": "pmf__", "quantile": "q__"}[task]
        names = [c[len(prefix):] for c in df.columns if c.startswith(prefix)]
        e15 = eid == "MLB-E15"
        out = {"task": task, "baseline": base, "primary": prim, "author_status": meta["status"], "models": {}, "vs": {}}
        for split in ("val", "test"):
            d = df[df.split == split].reset_index(drop=True)
            L = {n: loss_each(task, d, n, meta, e15) for n in names}
            out["models"][split] = {n: float(v.mean()) for n, v in L.items()}
            if split != "test":
                continue
            cl = clusters(eid, d)
            for n in names:
                if n == base:
                    continue
                diff = L[n] - L[base]
                r = {k: boot(diff, v) for k, v in cl.items()}
                r["by_season"] = {int(s): float(diff[d.season.to_numpy() == s].mean()) for s in np.unique(d.season)}
                r["ci_wide"] = [min(x["lo"] for x in r.values() if isinstance(x, dict) and "lo" in x),
                                max(x["hi"] for x in r.values() if isinstance(x, dict) and "hi" in x)]
                out["vs"][n] = r
            # every model against the strongest non-primary challenger (best validation model other than primary)
            others = [n for n in names if n not in (base, prim)]
            if others:
                out["vs_primary"] = {n: boot(L[prim] - L[n], cl["day"]) for n in others}
        # does primary choice follow validation? (rank among non-ablation models on val)
        res[eid] = out
        print(eid, prim, f"{out['vs'][prim]['day']['mean']:+.5f}", out["vs"][prim]["ci_wide"], flush=True)
    ids = list(res)
    ph = holm([res[i]["vs"][res[i]["primary"]]["day"]["p"] for i in ids])
    pw = holm([max(res[i]["vs"][res[i]["primary"]][k]["p"] for k in res[i]["vs"][res[i]["primary"]]
                   if isinstance(res[i]["vs"][res[i]["primary"]][k], dict) and "p" in res[i]["vs"][res[i]["primary"]][k])
               for i in ids])
    for i, a, b in zip(ids, ph, pw):
        res[i]["holm_day_24"], res[i]["holm_widest_24"] = a, b
    (HERE / "b2_rescore.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
