"""Audit leakage test for the Phase IV opponent-defence states: permute every outcome of games kicked off on/after 2023-10-01 in the
inputs of oppstate.build (log_states, team_games), rebuild into a scratch dir, and compare every state of earlier games (must be identical).
uv run python -m apex.resources run --name audit-nfl4 -- uv run python -m labs.audit.phase4.leak_opp"""
import json, pathlib, tempfile
import numpy as np, pandas as pd
from apex import ROOT
from labs.football.phase4.player import common4 as C, oppstate as O
OUT = ROOT / "labs" / "audit" / "phase4"
real = pd.read_parquet; cut = pd.Timestamp("2023-10-01", tz="UTC")
tg0 = real(O.OUT3 / "team_games.parquet"); kick = tg0.drop_duplicates("game_id").set_index("game_id").kick
rng = np.random.default_rng(1)
def perm(df, cols, post):
    df = df.copy()
    for c in cols:
        v = df[c].to_numpy().copy(); v[post] = rng.permutation(v[post]); df[c] = v
    return df
def patched(path, *a, **k):
    df = real(path, *a, **k); p = str(path)
    if p.endswith("log_states.parquet"):
        post = (df.game_id.map(kick) >= cut).to_numpy(); return perm(df, ["tgt", "rec", "rec_yds", "car", "rush_yds"], post)
    if p.endswith("team_games.parquet"):
        post = (df.kick >= cut).to_numpy(); return perm(df, ["T_att", "T_tgt", "T_comp", "T_pass_yds"], post)
    return df
S0, _, _ = (lambda s: (s, 0, 0))(real(C.OUT / "opp_states.parquet"))
tmp = pathlib.Path(tempfile.mkdtemp(dir=str(OUT)))
C.OUT = tmp; O.C.OUT = tmp; pd.read_parquet = patched
S1, _, _ = O.build()
pd.read_parquet = real
S0 = S0.set_index(["game_id", "def"]).sort_index(); S1 = S1.set_index(["game_id", "def"]).sort_index()
pre = (S0.index.get_level_values(0).map(kick) < cut)
cols = [c for c in S0.columns if "_h" in c]
bad = [c for c in cols if not np.allclose(S0.loc[pre, c].to_numpy(float), S1.loc[S0.index[pre], c].to_numpy(float), equal_nan=True)]
post_diff = float(np.abs(S0.loc[~pre, cols].to_numpy(float) - S1.loc[S0.index[~pre], cols].to_numpy(float)).max())
o = {"n_pre_rows": int(pre.sum()), "n_state_cols": len(cols), "cols_changed_pre": bad, "max_abs_change_post (power)": post_diff, "saved_state_equals_rebuild_unperturbed": None}
(OUT / "leak_opp.json").write_text(json.dumps(o, indent=1)); print(o)
