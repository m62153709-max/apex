"""Absence effects (BB-H17/H21/H22): how teammates' and opponents' output shifts when a high-usage player is out.

Residual = actual minus a no-injury-information projection (linear minutes x shrunk rate), players who appeared."""
import json

import numpy as np
import pandas as pd

from apex.metrics import paired_bootstrap
from labs.basketball.phase2 import models as M, research as R
from labs.basketball.phase2.data import OUT

STATS = ["min", "use", "pts", "reb", "ast", "fg3a"]


def table():
    par = json.loads(M.PARAMS.read_text())
    _, p, _ = R.base_data()
    f = R.frame_at(1)
    rows = pd.read_parquet(OUT / "research_rows.parquet")
    f = f.merge(rows[rows.h == 1][["game_id", "team_id", "athlete_id", "mhat_lin"]], on=["game_id", "team_id", "athlete_id"])
    u = p.assign(use=p.field_goals_attempted + 0.44 * p.free_throws_attempted + p.turnovers)
    f = f.merge(u[["game_id", "athlete_id", "use"]], on=["game_id", "athlete_id"], how="left")
    f["use"] = f.use.fillna(0)
    d = 3
    f["u_rate"] = (f[f"S{d}_use"] + 25 * 0.4) / (f[f"S{d}_min"] + 25)
    f["exp_min"] = f.mhat_lin
    f["exp_use"] = f.u_rate * f.mhat_lin
    for s in ["pts", "reb", "ast", "fg3a"]:
        dd, k = par["rate"][s]
        f["exp_" + s] = M.rate(f, s, dd, k, par["prior"]) * f.mhat_lin
    star = (f.em1 >= 28) & (f.u_rate >= f.u_rate.where(f.em1 >= 28).quantile(0.6)) & (f.share10 >= 0.5)
    f["star_out"] = (star & (f.status == 1)).astype(int)
    n = f.groupby(["game_id", "team_id"]).star_out.sum().rename("n_out").reset_index()
    f = f.merge(n, on=["game_id", "team_id"])
    f = f.merge(n.rename(columns={"team_id": "opp_id", "n_out": "opp_n_out"}), on=["game_id", "opp_id"], how="left")
    return f[(f.played == 1) & (f.season >= 2019) & (f.submitted == 1)]


def effect(f, flag, stat, subset):
    """Difference in mean residual between rows with and without the flag; date-clustered bootstrap CI."""
    d = f[subset]
    res = (d[stat] - d["exp_" + stat]).to_numpy(float)
    x = d[flag].to_numpy(bool)
    day = d.tip.dt.strftime("%Y-%m-%d").to_numpy()
    base = res[~x].mean()
    c = paired_bootstrap(res[x] - base, day[x])
    return {"n": int(x.sum()), "shift": round(float(c["mean"]), 3), "ci95": [round(float(v), 3) for v in c["ci95"]],
            "mean_expected": round(float(d["exp_" + stat][x].mean()), 2),
            "sd_ratio": round(float(res[x].std() / res[~x].std()), 3)}


def main():
    f = table()
    f["mate_out"] = f.n_out - f.star_out > 0
    f["opp_out"] = f.opp_n_out > 0
    starter = f.st_ew >= 0.5
    out = {}
    for label, seasons in (("discovery_2019_2024", f.season <= 2024), ("replication_2025_2027", f.season >= 2025)):
        out[label] = {who: {s: effect(f, flag, s, sub & seasons) for s in STATS}
                      for who, flag, sub in (("teammate_starters", "mate_out", starter), ("teammate_bench", "mate_out", ~starter),
                                             ("opponents", "opp_out", f.st_ew >= 0))}
    (OUT / "absence.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k)
        for who, d in v.items():
            print(" ", who, {s: (e["shift"], e["ci95"], e["sd_ratio"]) for s, e in d.items()})


if __name__ == "__main__":
    main()
