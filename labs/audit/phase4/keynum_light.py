"""Light part of the E53 audit: own rescoring of the saved pmfs (no refit). uv run python -m labs.audit.phase4.keynum_light"""
import json
import numpy as np, pandas as pd
from apex import ROOT
OUT = ROOT / "labs" / "audit" / "phase4"; MOFF = 90
res = {}
# (1) own rescoring of saved E53
d = pd.read_parquet(ROOT / "artifacts" / "predictions" / "NFL-E53.parquet")
y = d.y.to_numpy(int)
def ls(c): P = np.stack(d["pmf__" + c].to_numpy()); return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
t = pd.to_datetime(d.event_time); wk = (t.dt.year.astype(str) + "-" + t.dt.strftime("%V")).to_numpy()
def boot(diff, cl, B_=4000, seed=3):
    _, inv = np.unique(cl, return_inverse=True); s = np.bincount(inv, weights=diff); c = np.bincount(inv).astype(float)
    j = np.random.default_rng(seed).integers(0, len(s), (B_, len(s))); b = s[j].sum(1) / c[j].sum(1)
    return [float(diff.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
L = {c: ls(c) for c in ("gauss", "key", "key5", "skellam")}
res["saved_rescore"] = {f"{a}-{b}": {"week": boot(L[a] - L[b], wk), "game": boot(L[a] - L[b], np.arange(len(y)).astype(str)), "season": boot(L[a] - L[b], d.season.astype(str).to_numpy())}
                        for a, b in (("key", "gauss"), ("key", "skellam"), ("key", "key5"))}
res["by_season"] = {int(s): float((L["key"] - L["gauss"])[d.season.to_numpy() == s].mean()) for s in sorted(d.season.unique())}
res["n"] = len(y)

(OUT / "keynum_light.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
