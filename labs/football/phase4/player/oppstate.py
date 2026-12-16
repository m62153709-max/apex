"""Opponent-defence states by position (NFL-E4x opponent adjustment).
Per defence and game: what the opposing offence's players of each position produced against it (targets share, yards per
target, catch rate, yards per carry of RBs, pass yards per attempt, completion rate). Pre-game exponentially discounted
numerator/denominator counts (half-lives 8/16 games, offseason retention 0.5) so that any shrinkage (k) can be applied later.
uv run python -m labs.football.phase4.player.oppstate
"""
import numpy as np
import pandas as pd

from labs.football.phase3.workload.common import OUT as OUT3
from labs.football.phase4.player import common4 as C

HLS = (8, 16)
OFF = 0.5
METRICS = {  # name: (num, den)
    **{f"vol_{p}": (f"tgt_{p}", "T_tgt") for p in ("WR", "TE", "RB")},
    **{f"eff_{p}": (f"recyds_{p}", f"tgt_{p}") for p in ("WR", "TE", "RB")},
    **{f"cr_{p}": (f"rec_{p}", f"tgt_{p}") for p in ("WR", "TE", "RB")},
    "car_eff": ("rushyds_RB", "car_RB"),
    "pass_eff": ("T_pass_yds", "T_att"),
    "pass_cr": ("T_comp", "T_att"),
}
RAW = sorted({x for v in METRICS.values() for x in v})


def build():
    L = pd.read_parquet(OUT3 / "log_states.parquet", columns=["game_id", "team", "position", "tgt", "rec", "rec_yds", "car", "rush_yds"])
    L["position"] = L.position.replace({"FB": "RB"})
    tg = pd.read_parquet(OUT3 / "team_games.parquet")[["game_id", "team", "opp", "kick", "season", "T_att", "T_tgt", "T_comp", "T_pass_yds"]]
    parts = {}
    for p in ("WR", "TE", "RB"):
        d = L[L.position == p].groupby(["game_id", "team"])[["tgt", "rec", "rec_yds", "car", "rush_yds"]].sum()
        parts[p] = d.rename(columns={"tgt": f"tgt_{p}", "rec": f"rec_{p}", "rec_yds": f"recyds_{p}", "car": f"car_{p}", "rush_yds": f"rushyds_{p}"})
    O = tg.set_index(["game_id", "team"])
    for p, d in parts.items():
        O = O.join(d, how="left")
    O = O.fillna(0.0).reset_index()
    O = O[O["T_att"].notna()]
    # defence view: defence = opponent of the offence
    Dg = O.rename(columns={"team": "off_team", "opp": "def"}).sort_values(["def", "kick"]).reset_index(drop=True)
    out = []
    for dname, g in Dg.groupby("def", sort=False):
        X = {m: g[m].to_numpy(float) for m in RAW}
        ssn = g.season.to_numpy()
        for h in HLS:
            lam = 0.5 ** (1 / h)
        rows = {f"{m}_h{h}": np.zeros(len(g)) for m in RAW for h in HLS}
        D = {(m, h): 0.0 for m in RAW for h in HLS}
        for i in range(len(g)):
            for (m, h), v in D.items():
                rows[f"{m}_h{h}"][i] = v            # state BEFORE game i
            for h in HLS:
                lam = 0.5 ** (1 / h)
                for m in RAW:
                    v = D[(m, h)]
                    if i > 0 and ssn[i] != ssn[i - 1]:
                        v *= OFF
                    D[(m, h)] = v * lam + X[m][i]
        out.append(pd.concat([g[["game_id", "def", "season"]].reset_index(drop=True), pd.DataFrame(rows)], axis=1))
    S = pd.concat(out, ignore_index=True)
    ref = Dg[Dg.season.between(2013, 2017)][RAW].sum()
    refd = {m: float(ref[n] / max(ref[d], 1e-9)) for m, (n, d) in METRICS.items()}
    avg_den = {m: float(Dg[Dg.season.between(2013, 2017)][d].mean()) for m, (n, d) in METRICS.items()}
    S.to_parquet(C.OUT / "opp_states.parquet")
    import json
    (C.OUT / "opp_ref.json").write_text(json.dumps({"ref": refd, "avg_den": avg_den}, indent=1))
    return S, refd, avg_den


if __name__ == "__main__":
    S, r, a = build()
    print(S.shape, r, a)
