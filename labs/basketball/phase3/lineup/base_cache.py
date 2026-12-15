"""Cache Phase II baseline pieces needed for fair comparison: game frame, Phase II roster team features (box + wowy),
and tuned-WOWY variants (hyper-parameters chosen on validation only). Outputs under data/processed/basketball_p3/."""
import json
import sys

import pandas as pd

from labs.basketball.phase2 import models as M, research as R2, roster as RO
from labs.basketball.phase2.data import OUT as OUT2
from labs.basketball.phase3.lineup import gamefeat as GF
from labs.basketball.phase3.lineup.stints import OUT


def tf_for(lam, hl, ps, data, rows, tag):
    path = OUT / f"tf_wowy_{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    par = json.loads(M.PARAMS.read_text())
    values = RO.wowy_values(data[1], data[0], lam=lam, half_life_days=hl, prior_scale=ps)
    fr = R2.frame_at(1)
    tf = RO.team_features(fr, rows[rows.h == 1], values, par)
    tf.to_parquet(path, index=False)
    return tf


if __name__ == "__main__":
    data = R2.base_data()
    rows = pd.read_parquet(OUT2 / "research_rows.parquet")
    GF.base_frame()
    tf_for(60.0, 365.0, 18.0, data, rows, "default")
    grid = [(20, 365, 18), (200, 365, 18), (60, 180, 18), (60, 730, 18), (60, 365, 9), (60, 365, 27), (200, 730, 18), (20, 180, 9)]
    for lam, hl, ps in grid:
        tf_for(float(lam), float(hl), float(ps), data, rows, f"{lam}_{hl}_{ps}")
        print("done", lam, hl, ps, flush=True)
