"""Audit batch two: future-perturbation test of the NFL Phase II player table (labs/football/phase2/table.py).

All snap counts, player stat lines and injury-report statuses of games kicking off at or after CUT are randomly
permuted. Every column of every row for a game BEFORE the cut must be unchanged (features use earlier games and this
week's report only; `played` and y_* are the game's own outcome and are compared too).
Read-only on data/raw. `uv run python -m labs.audit.phase2.nfl_leak` -> labs/audit/phase2/nfl_leak.json
"""
import json

import numpy as np
import pandas as pd

from apex import ROOT
from labs.football.phase2 import common as C, table as T

CUT = pd.Timestamp("2023-10-01", tz="UTC")
START = 2021


def main():
    rng = np.random.default_rng(11)
    g = C.load_games()
    kick = g.set_index("game_id").kick
    o_stats, o_snaps, o_inj = T.load_stats, C.snaps, C.injuries

    def late(ids):
        return (ids.map(kick) >= CUT).to_numpy()

    def snaps(current=None):
        s = o_snaps(current).copy()
        m = late(s.game_id)
        for c in ("offense_snaps", "offense_pct", "defense_pct"):
            s.loc[m, c] = rng.permutation(s.loc[m, c].to_numpy())
        return s

    def stats(current=None):
        s = o_stats(current).copy()
        m = late(s.game_id)
        for c in [c for c in s.columns if c not in ("player_id", "game_id")]:
            s.loc[m, c] = rng.permutation(s.loc[m, c].to_numpy())
        return s

    def inj(gg, current=None):
        s = o_inj(gg, current).copy()
        m = late(s.game_id)
        for c in ("report_status", "practice_status"):
            s.loc[m, c] = rng.permutation(s.loc[m, c].to_numpy())
        return s

    base = T.build_table(start=START)
    T.load_stats, C.snaps, C.injuries = stats, snaps, inj
    try:
        pert = T.build_table(start=START)
    finally:
        T.load_stats, C.snaps, C.injuries = o_stats, o_snaps, o_inj
    b = base[base.kick < CUT].reset_index(drop=True)
    p = pert[pert.kick < CUT].reset_index(drop=True)
    same_rows = bool((b.event_id == p.event_id).all()) and len(b) == len(p)
    diff = {}
    if same_rows:
        for c in b.columns:
            x, y = b[c], p[c]
            if x.dtype.kind in "fiu":
                d = float(np.nanmax(np.abs(x.to_numpy(float) - y.to_numpy(float)))) if len(x) else 0.0
                if d > 0:
                    diff[c] = d
            elif not x.equals(y):
                diff[c] = "differs"
    late_changed = bool(int((base.kick >= CUT).sum()) != int((pert.kick >= CUT).sum())
                        or float(base[base.kick >= CUT].y_snaps.sum()) != float(pert[pert.kick >= CUT].y_snaps.sum()))
    out = {"cut": str(CUT), "rows_before_cut": len(b), "rows_after_cut": int((base.kick >= CUT).sum()),
           "same_row_set": same_rows, "columns_changed_before_cut": diff,
           "perturbation_did_change_later_outcomes": late_changed}
    (ROOT / "labs" / "audit" / "phase2" / "nfl_leak.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
