"""Dry run of shadow_player_p_play on a historical slate (outcomes hidden), nothing written to the ledger."""
import sys
import time
import numpy as np
import pandas as pd
from apex.metrics import log_loss
from labs.basketball.phase2 import models as M, pipeline as P, research as R
from labs.basketball.phase3.minutes import shadow as S

def main(now="2026-12-11T12:00:00Z"):
    now = pd.Timestamp(now)
    g, p, inj = R.base_data()
    truth = p.set_index(["game_id", "athlete_id"]).minutes.gt(0)
    g = g.copy(); fut = g.tip > now
    g.loc[fut, "completed"] = False; g.loc[fut, "status_type_name"] = "STATUS_SCHEDULED"
    g.loc[~fut, "status_type_name"] = g.loc[~fut, "status_type_name"]
    p = p[p.game_id.isin(g.game_id[g.completed])]
    inj = inj[inj.report_utc <= now]
    t0 = time.time()
    f = P.frame(g, p, P.status_for(inj, g, 1, live_as_of=now), first_season=2015)
    t1 = time.time()
    done = set(g.game_id[g.completed]); up = set(g.game_id[(g.tip > now + pd.Timedelta(minutes=10)) & (g.tip < now + pd.Timedelta(hours=36))])
    te = f[f.game_id.isin(up)]
    ph = {f"nba-{int(r.game_id)}:p{int(r.athlete_id)}": float(v) for r, v in zip(te.itertuples(), M.p_play(M.fit_pplay(f[f.game_id.isin(done) & (f.season >= 2019)]), te.reset_index(drop=True)))}
    t2 = time.time()
    out = S.shadow_player_p_play(g, p, inj, {"snapshot": {"file": "replay", "retrieved_at": None}}, now, f=f, phase2=ph)
    t3 = time.time()
    print("frame_s", round(t1 - t0), "phase2_fit_s", round(t2 - t1), "shadow_s", round(t3 - t2), "n", len(out),
          "fallbacks", sum(v["fallback"] for v in out.values()))
    ids = [k for k, v in out.items() if not v["fallback"]]
    y = np.array([truth.get((int(k.split(":")[0][4:]), int(k.split("p")[-1])), False) for k in ids], float)
    a = np.array([out[k]["p_play_v3"] for k in ids]); b = np.array([ph[k] for k in ids])
    print("slate log loss v3", round(log_loss(y, np.clip(a, 1e-4, 1 - 1e-4)), 4), "phase2", round(log_loss(y, np.clip(b, 1e-4, 1 - 1e-4)), 4), "n", len(y))
    t4 = time.time(); S.shadow_player_p_play(g, p, inj, {"snapshot": {}}, now, f=f, phase2=ph); print("cached_model_s", round(time.time() - t4))
    print(next(iter(out.values())))

if __name__ == "__main__":
    main(*sys.argv[1:])
