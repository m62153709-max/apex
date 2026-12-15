"""Phase III audit: independent rescoring (own scorers, corrected quantile-level weights, clustered bootstrap, Holm per sport)
of NFL-E22..E39, MLB-E20..E25, TEN-E17..E26 from saved predictions (artifacts/predictions). Output rescore.json
  uv run python -m labs.audit.phase3.rescore [ID ...]"""
import json
import sys
import numpy as np
import pandas as pd
from apex import ROOT
from labs.audit.phase2.b2_rescore import boot, holm, stack

EXP, PRED, OUT = ROOT / "research" / "experiments", ROOT / "artifacts" / "predictions", ROOT / "labs" / "audit" / "phase3"
IDS = [f"NFL-E{i}" for i in list(range(22, 38)) + [39]] + [f"MLB-E{i}" for i in range(20, 26)] + [f"TEN-E{i}" for i in range(17, 27)]
LOGS = {"MLB-E21", "MLB-E25", "TEN-E23", "TEN-E24", "NFL-E36"}      # pre-registered log-score primaries (categorical / exact margin)
B_ = 2000


def qloss(y, q, lv):
    lv = np.asarray(lv, float)
    edges = np.concatenate([[0], (lv[1:] + lv[:-1]) / 2, [1]])
    w = np.diff(edges)                                  # width of the tau interval each level represents
    r = y[:, None] - q
    return 2 * (np.maximum(lv * r, (lv - 1) * r) * w).sum(1)


def loss(task, d, n, meta, log):
    y = d.y.to_numpy(float)
    if task == "binary":
        p = np.clip(d["p__" + n].to_numpy(float), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if task == "count":
        pmf = stack(d["pmf__" + n]); yi = y.astype(int)
        if log:
            return -np.log(np.clip(pmf[np.arange(len(yi)), yi], 1e-12, 1))
        cdf = np.cumsum(pmf, 1)
        cdf = np.pad(cdf, ((0, 0), (0, max(0, int(yi.max()) + 1 - cdf.shape[1]))), constant_values=1.0)
        return ((cdf - (np.arange(cdf.shape[1])[None] >= yi[:, None])) ** 2).sum(1)
    return qloss(y, stack(d["q__" + n]), meta["quantile_levels"])


def clusters(eid, d):
    t = pd.to_datetime(d.event_time, utc=True)
    c = {"day": t.dt.strftime("%Y-%m-%d").to_numpy(), "week": t.dt.strftime("%G-%V").to_numpy()}
    ev = d.event_id.astype(str)
    if eid.startswith("NFL"):
        core = ev.str.split("|").str[-1] if eid in ("NFL-E22", "NFL-E30", "NFL-E31") else ev
        c["game"] = core.str.split(":").str[0].to_numpy()
        if "p0" in ev.iloc[0] or ":p" in ev.iloc[0]:
            c["player"] = core.str.split(":p").str[1].to_numpy() if eid not in ("NFL-E31",) else core.str.split(":").str[1].to_numpy()
    elif eid.startswith("MLB"):
        c["game"] = ev.str.extract(r"^([A-Z]{3}\d{9})")[0].fillna(ev).to_numpy()
    else:
        c["tourney"] = ev.str.split("-").str[:2].str.join("-").to_numpy()
    return c


def main(ids):
    f = OUT / "rescore.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    for eid in ids:
        meta = json.loads((EXP / f"{eid}.json").read_text())
        df = pd.read_parquet(PRED / f"{eid}.parquet")
        task, base, prim = meta["task"], meta["baseline"], meta["primary"]
        pre = {"binary": "p__", "count": "pmf__", "quantile": "q__"}[task]
        names = [c[len(pre):] for c in df.columns if c.startswith(pre)]
        log = eid in LOGS
        d = df[df.split == "test"].reset_index(drop=True)
        L = {n: loss(task, d, n, meta, log) for n in names}
        cl = clusters(eid, d)
        o = {"task": task, "baseline": base, "primary": prim, "author_status": meta["status"], "n": len(d), "metric": "logscore" if log else ("pinball-weighted CRPS" if task == "quantile" else "CRPS/logloss"),
             "means": {n: float(v.mean()) for n, v in L.items()}, "vs_baseline": {}}
        for n in names:
            if n == base:
                continue
            diff = L[n] - L[base]
            r = {k: boot(diff, v) for k, v in cl.items()}
            r["by_season"] = {int(s): float(diff[d.season.to_numpy() == s].mean()) for s in np.unique(d.season)}
            r["ci_wide"] = [min(x["lo"] for x in r.values() if isinstance(x, dict) and "lo" in x), max(x["hi"] for x in r.values() if isinstance(x, dict) and "hi" in x)]
            r["p_wide"] = max(x["p"] for x in r.values() if isinstance(x, dict) and "p" in x)
            o["vs_baseline"][n] = r
        res[eid] = o
        v = o["vs_baseline"][prim]
        print(eid, prim, "-", base, f"{v['day']['mean']:+.5f}", [round(x, 5) for x in v["ci_wide"]], o["metric"], flush=True)
        f.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or IDS)
