"""Is MATH-H07's 'extreme margins are under-predicted' a tail-shape effect or a stale scale?
Rescale each model's sigma by the validation RMS of z and recount. `uv run python -m labs.audit.phase2.math_tails`
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

MODELS = {"NBA ridge": ("BB-E02", "ridge_full"), "NCAAM ridge": ("BB-E07", "ridge_full"),
          "NFL ridge": ("NFL-E05", "ridge_margin"), "NBA kalman": ("MATH-E19", "kalman"),
          "NFL kalman": ("MATH-E17", "kalman")}


def main():
    out = {}
    for name, (eid, m) in MODELS.items():
        d = pd.read_parquet(f"artifacts/predictions/{eid}.parquet")
        z = ((d.y - d[f"mu__{m}"]) / d[f"sigma__{m}"]).to_numpy()
        v, t = (d.split == "val").to_numpy(), (d.split == "test").to_numpy()
        k = float(np.sqrt(np.mean(z[v] ** 2)))
        out[name] = {"val_z_rms": k, "test_z_rms": float(np.sqrt(np.mean(z[t] ** 2))),
                     **{f"|z|>{c}": {"nominal": float(2 * norm.sf(c)), "as_published": float(np.mean(np.abs(z[t]) > c)),
                                     "val_rescaled": float(np.mean(np.abs(z[t] / k) > c))} for c in (1.96, 2.576, 3.0)}}
    Path("labs/audit/phase2/math_tails.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
