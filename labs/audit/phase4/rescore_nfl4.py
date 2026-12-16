"""Phase IV NFL audit: own rescoring from saved predictions (artifacts/predictions) with width-weighted quantile CRPS
and day/week/game/player clustered bootstrap (widest kept). Writes rescore_nfl4.json.
uv run python -m labs.audit.phase4.rescore_nfl4"""
import json
import numpy as np
import pandas as pd
from apex import ROOT
from labs.audit.phase2.b2_rescore import boot, stack

PRED = ROOT / "artifacts" / "predictions"; EXP = ROOT / "research" / "experiments"; OUT = ROOT / "labs" / "audit" / "phase4"


def qloss(y, q, lv):
    lv = np.asarray(lv, float)
    edges = np.concatenate([[0], (lv[1:] + lv[:-1]) / 2, [1]]); w = np.diff(edges)
    r = y[:, None] - q
    return 2 * (np.maximum(lv * r, (lv - 1) * r) * w).sum(1)


def holm(ps):
    o = sorted(ps, key=ps.get); out = {}; m = 0
    for i, k in enumerate(o):
        m = max(m, min(1, (len(o) - i) * ps[k])); out[k] = m
    return out


def cl(d):
    ev = d.event_id.astype(str).str.split("|").str[-1]
    t = pd.to_datetime(d.event_time)
    return {"day": t.dt.strftime("%Y-%m-%d").to_numpy(), "week": t.dt.strftime("%G-%V").to_numpy(),
            "game": ev.str.split(":").str[0].to_numpy(), "player": ev.str.split(":").str[1].to_numpy()}


def comp(d, L, a, b):
    diff = L[a] - L[b]; c = cl(d)
    r = {k: boot(diff, v) for k, v in c.items()}
    bs = [x for x in r.values()]
    r["ci_wide"] = [min(x["lo"] for x in bs), max(x["hi"] for x in bs)]
    r["p_wide"] = max(x["p"] for x in bs); r["mean"] = float(diff.mean())
    r["by_season"] = {int(s): float(diff[d.season.to_numpy() == s].mean()) for s in np.unique(d.season)}
    return r


res = {}
for i, st in zip(range(42, 49), ["targets", "rec", "rec_yds", "carries", "rush_yds", "pass_att", "pass_yds"]):
    eid = f"NFL-E{i}"; m = json.loads((EXP / f"{eid}.json").read_text()); d = pd.read_parquet(PRED / f"{eid}.parquet")
    d = d[d.split == "test"].reset_index(drop=True)
    L = {n: qloss(d.y.to_numpy(float), stack(d["q__" + n]), m["quantile_levels"]) for n in m["models"]}
    res[eid] = {"stat": st, "n": len(d), "means": {k: float(v.mean()) for k, v in L.items()},
                "struct_minus_ctx": comp(d, L, "structural", "ctx"), "ctx_minus_tuned": comp(d, L, "ctx", "tuned"),
                "struct_minus_p2prim": comp(d, L, "structural", "p2prim"), "ctx_minus_p2prim": comp(d, L, "ctx", "p2prim"),
                "struct_minus_tuned": comp(d, L, "structural", "tuned")}
    print(eid, st, {k: round(v["mean"], 4) for k, v in res[eid].items() if isinstance(v, dict) and "mean" in v}, res[eid]["struct_minus_ctx"]["ci_wide"], flush=True)
for fam in ("struct_minus_ctx", "ctx_minus_tuned"):
    h = holm({e: res[e][fam]["p_wide"] for e in res}); [res[e][fam].__setitem__("holm_wide", h[e]) for e in res]
for eid, a, b in (("NFL-E49", "ctx", "tuned"), ("NFL-E49", "structural", "ctx"), ("NFL-E50", "opp_shrunk", "ctx"), ("NFL-E50", "opp_raw", "ctx")):
    m = json.loads((EXP / f"{eid}.json").read_text()); d = pd.read_parquet(PRED / f"{eid}.parquet"); d = d[d.split == "test"].reset_index(drop=True)
    L = {n: qloss(d.y.to_numpy(float), stack(d["q__" + n]), m["quantile_levels"]) for n in m["models"]}
    res[f"{eid}:{a}-{b}"] = {"n": len(d), "means": {k: float(v.mean()) for k, v in L.items()}, **comp(d, L, a, b)}
    print(eid, a, b, res[f"{eid}:{a}-{b}"]["mean"], res[f"{eid}:{a}-{b}"]["ci_wide"], flush=True)
(OUT / "rescore_nfl4.json").write_text(json.dumps(res, indent=1))
