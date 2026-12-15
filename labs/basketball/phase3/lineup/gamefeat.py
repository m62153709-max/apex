"""Game-level features from rating paths: expected-minutes-weighted roster strength (same weights as Phase II roster.team_features)."""
import json
import pickle

import numpy as np
import pandas as pd

from labs.basketball import common as C
from labs.basketball.phase2 import game_models as GM, models as M, pipeline as P, research as R2, roster as RO
from labs.basketball.phase2.data import OUT as OUT2
from labs.basketball.phase3.lineup.stints import OUT

H = 1


def base_frame():
    path = OUT / "game_frame_h1.parquet"
    if path.exists():
        return pd.read_parquet(path)
    data = R2.base_data()
    g, p, inj = data
    gf = GM.nba_frame(GM.nba_base(g, p, P.status_for(inj, g, H)))
    gf.to_parquet(path, index=False)
    return gf


def player_rows():
    """(frame, rows) at cutoff 1h: per team-game-player expected-minute weights (Phase II minutes model) and tonight/recent weights."""
    fr = R2.frame_at(H)
    rows = pd.read_parquet(OUT2 / "research_rows.parquet")
    rows = rows[rows.h == H]
    f = fr[["game_id", "team_id", "athlete_id", "tip", "share10", "em1", "pos", "new_team", "status"] + [c for c in fr.columns if c in ("S4_min", "S4_pts", "S4_use")]].merge(
        rows[["game_id", "team_id", "athlete_id", "p_play", "mhat"]], on=["game_id", "team_id", "athlete_id"], how="inner")
    tonight = (f.p_play * f.mhat).astype(float)
    recent = (f.share10 * f.em1).astype(float)
    f["w_tn"] = 240.0 * tonight / tonight.groupby([f.game_id, f.team_id]).transform("sum").clip(lower=1)
    f["w_rc"] = 240.0 * recent / recent.groupby([f.game_id, f.team_id]).transform("sum").clip(lower=1)
    f["short_min"] = tonight
    f["month"] = f.tip.dt.strftime("%Y-%m")
    return f


def lookup(f, D, path, kind):
    """kind: 'off' -> theta_off, 'def' -> -theta_def (positive = good), per player-row at the row's month."""
    idx = f.athlete_id.map(D.pos).fillna(-1).astype(int).to_numpy()
    mon = f.month.to_numpy()
    out = np.zeros(len(f))
    P_ = D.P
    for m in np.unique(mon):
        th = path.get(m)
        if th is None:
            continue
        sel = (mon == m) & (idx >= 0)
        j = idx[sel]
        out[sel] = th[j] if kind == "off" else -th[P_ + j]
    return out


def team_agg(f, off, de, prefix, extra=None):
    """Per (game, team): minutes-weighted mean rating (lvl) and change vs recent rotation (dlt) for off, def, net."""
    g = f[["game_id", "team_id", "w_tn", "w_rc", "short_min"]].copy()
    cols = {"off": off, "def": de, "net": off + de}
    if extra is not None:
        cols.update(extra)
    for k, v in cols.items():
        g[f"{prefix}{k}_lvl"] = g.w_tn / 240.0 * v
        g[f"{prefix}{k}_dlt"] = (g.w_tn - g.w_rc) / 240.0 * v
    g = g.drop(columns=["w_tn", "w_rc"]).groupby(["game_id", "team_id"]).sum().reset_index()
    return g


def attach_diff(gf, tf, cols):
    return RO.attach(gf.copy(), tf, cols)
