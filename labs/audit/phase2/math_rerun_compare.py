"""Compare an isolated rerun of the mathematics lab with the saved originals.

`uv run python -m labs.audit.phase2.math_rerun_compare <copy_of_repo>` writes labs/audit/phase2/math_rerun.json.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def main(copy):
    copy, out = Path(copy), {}
    for i in range(1, 25):
        eid = f"MATH-E{i:02d}"
        a, b = (pd.read_parquet(r / f"artifacts/predictions/{eid}.parquet") for r in (Path("."), copy))
        ma, mb = (json.loads((r / f"research/experiments/{eid}.json").read_text()) for r in (Path("."), copy))
        num = [c for c in a.columns if c.startswith(("p__", "mu__", "sigma__")) or c == "y"]
        same = list(a.columns) == list(b.columns) and list(a.event_id) == list(b.event_id)
        out[eid] = {"same_rows_and_columns": bool(same),
                    "max_abs_diff": float(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)).max()) if same else None,
                    "status_same": ma["status"] == mb["status"],
                    "rerun_saved_at": mb["saved_at"], "original_saved_at": ma["saved_at"]}
        assert mb["saved_at"] > ma["saved_at"], f"{eid}: copy was not rerun"
    r = "labs/mathematics/results_sim.json"
    out["results_sim_identical"] = json.loads(Path(r).read_text()) == json.loads((copy / r).read_text())
    Path("labs/audit/phase2/math_rerun.json").write_text(json.dumps(out, indent=1))
    worst = max(v["max_abs_diff"] for k, v in out.items() if k.startswith("MATH"))
    print("worst max_abs_diff", worst, "all aligned", all(v["same_rows_and_columns"] for k, v in out.items() if k.startswith("MATH")),
          "results_sim identical", out["results_sim_identical"])


if __name__ == "__main__":
    main(sys.argv[1])
