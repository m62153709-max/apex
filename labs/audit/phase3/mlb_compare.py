"""Phase II vs Phase III corrected predictions on the common event ids (are the E20..E24 reruns faithful?).
  uv run python -m labs.audit.phase3.mlb_compare"""
import json
import numpy as np, pandas as pd
from apex import ROOT
P = ROOT / "artifacts" / "predictions"
out = {}
for old, new in (("MLB-E08", "MLB-E20"), ("MLB-E15", "MLB-E21"), ("MLB-E16", "MLB-E22"), ("MLB-E19", "MLB-E23"), ("MLB-E17", "MLB-E24")):
    a, b = pd.read_parquet(P / f"{old}.parquet"), pd.read_parquet(P / f"{new}.parquet")
    a = a[a.split == "test"].set_index("event_id"); b = b[b.split == "test"].set_index("event_id")
    com = a.index.intersection(b.index)
    r = {"n_old_test": len(a), "n_new_test": len(b), "n_common": len(com), "only_old": int(len(a) - len(com)), "only_new": int(len(b) - len(com))}
    for c in [c for c in a.columns if c.startswith(("p__", "pmf__"))]:
        if c not in b.columns:
            continue
        if c.startswith("p__"):
            d = np.abs(a.loc[com, c].to_numpy(float) - b.loc[com, c].to_numpy(float))
        else:
            d = np.abs(np.stack(a.loc[com, c].to_numpy()).astype(float) - np.stack(b.loc[com, c].to_numpy()).astype(float)).max(1)
        r[c] = {"max": float(d.max()), "share_changed_gt_1e-6": float((d > 1e-6).mean()), "mean": float(d.mean())}
    out[new] = r; print(new, json.dumps(r)[:600], flush=True)
json.dump(out, open(ROOT / "labs/audit/phase3/mlb_compare.json", "w"), indent=1)
