"""Compare the isolated-copy rerun of labs.basketball.phase2.exp_player with the repo predictions.
The copy path is passed as argv[1]. Writes b1_rerun_players.json."""
import json
import os
import sys

import numpy as np
import pandas as pd

from apex import ROOT

B = sys.argv[1] + "/artifacts/predictions"
out = {}
for n in range(9, 17):
    i = f"BB-E{n:02d}"
    a = pd.read_parquet(ROOT / "artifacts" / "predictions" / f"{i}.parquet")
    b = pd.read_parquet(f"{B}/{i}.parquet")
    m = a.merge(b, on=["event_id", "split"], suffixes=("_a", "_b"))
    worst = 0.0
    for c in a.columns:
        if c.startswith(("p__", "mu__", "sigma__", "pmf__", "q__")) or c == "y":
            x, y = m[c + "_a" if c + "_a" in m else c], m[c + "_b" if c + "_b" in m else c]
            if c.startswith(("pmf__", "q__")):
                x, y = np.stack(x.to_numpy()), np.stack(y.to_numpy())
            worst = max(worst, float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))))
    out[i] = {"rerun": os.path.getmtime(f"{B}/{i}.parquet") > os.path.getmtime(ROOT / "labs/audit/phase2/bb_leak.json"),
              "rows": [len(a), len(b), len(m)], "max_abs_diff": worst}
(ROOT / "labs/audit/phase2/b1_rerun_players.json").write_text(json.dumps(out, indent=1))
print(out)
