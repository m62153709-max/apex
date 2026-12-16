"""Own rescoring of NFL-E51 (binary), E52 (16-cell pmf log score), E40 from saved predictions; day/game clustered bootstrap, widest kept.
uv run python -m labs.audit.phase4.dep_rescore"""
import json
import numpy as np, pandas as pd
from apex import ROOT
from labs.audit.phase2.b2_rescore import boot, stack
PRED = ROOT / "artifacts" / "predictions"; OUT = ROOT / "labs" / "audit" / "phase4"
res = {}
def cl(d):
    ev = d.event_id.astype(str)
    game = ev.str.extract(r"(\d{4}_\d{2}_[A-Z]+_[A-Z]+)")[0].fillna(ev)
    return {"day": d.event_time.astype(str).to_numpy(), "game": game.to_numpy()}
def comp(d, diff):
    r = {k: boot(diff, v) for k, v in cl(d).items()}
    return {"mean": float(diff.mean()), "ci_wide": [min(x["lo"] for x in r.values()), max(x["hi"] for x in r.values())], "p_wide": max(x["p"] for x in r.values())}
d = pd.read_parquet(PRED / "NFL-E51.parquet"); d = d[d.split == "test"].reset_index(drop=True); y = d.y.to_numpy(float)
ll = lambda c: -(y * np.log(np.clip(d["p__" + c], 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - d["p__" + c], 1e-12, 1))).to_numpy()
res["E51"] = {"n": len(d), "sim-ind": comp(d, ll("simulation") - ll("independent")), "gc-ind": comp(d, ll("gaussian_copula") - ll("independent")), "sim-gc": comp(d, ll("simulation") - ll("gaussian_copula"))}
d = pd.read_parquet(PRED / "NFL-E52.parquet"); d = d[d.split == "test"].reset_index(drop=True); yi = d.y.to_numpy(int)
L = {c: -np.log(np.clip(stack(d["pmf__" + c])[np.arange(len(d)), yi], 1e-12, 1)) for c in ("independent", "gaussian_copula", "mixture")}
res["E52"] = {"n": len(d), "levels": {k: float(v.mean()) for k, v in L.items()}, "gc-ind": comp(d, L["gaussian_copula"] - L["independent"]), "mix-gc": comp(d, L["mixture"] - L["gaussian_copula"])}
res["E52"]["by_pair"] = {}
for pt, i in d.groupby("group__pos").groups.items():
    s = d.loc[i].reset_index(drop=True); diff = (L["gaussian_copula"] - L["independent"])[np.asarray(i)]
    res["E52"]["by_pair"][pt] = {"n": len(s), **comp(s, diff)}
(OUT / "dep_rescore.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
