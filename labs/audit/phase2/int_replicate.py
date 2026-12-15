"""Independent check of INT-E05: own ratings baseline and own parser of the cached Open-Meteo files.
uv run python -m labs.audit.phase2.int_replicate
"""
import json

import numpy as np
import pandas as pd

from apex import RAW, ROOT
from labs.audit.stats import cluster_test, crps

W = RAW / "nfl" / "phase2_wx"


def wind_table(games, kind, col):
    out = {}
    for date, d in games.groupby("gameday"):
        ids = sorted(d.stadium_id.unique())
        j = json.loads((W / f"{kind}_{date}.json").read_text())
        j = dict(zip(ids, j if isinstance(j, list) else [j]))
        for x in d.itertuples():
            h = j[x.stadium_id]["hourly"]
            t = pd.to_datetime(pd.Series(h["time"]), utc=True)
            k = x.kickoff.floor("h")
            v = pd.Series(h[col], dtype=float)[(t >= k) & (t < k + pd.Timedelta(hours=4))]
            if len(v) == 4 and v.notna().all():
                out[x.game_id] = v.mean()
    return out


def main():
    g = pd.read_csv(RAW / "nfl" / "intelligence" / "games.csv")
    g = g[(g.season >= 2008) & g.total.notna()].copy()
    g["kickoff"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.tz_localize(
        "America/New_York").dt.tz_convert("UTC")
    g = g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    # baseline: each team's mean game total over its previous 16 games, strictly earlier calendar days
    long = pd.concat([g[["game_id", "gameday", "total", s]].rename(columns={s: "team"})
                      for s in ("home_team", "away_team")]).sort_values(["team", "gameday"])
    long["r"] = long.groupby("team").total.transform(lambda s: s.shift().rolling(16, min_periods=1).mean())
    r = long.set_index(["game_id", "team"]).r
    day = g.groupby("gameday").total.mean().shift().rolling(60, min_periods=1).mean()
    g["lg"] = g.gameday.map(day)
    for side, c in (("home_team", "rh"), ("away_team", "ra")):
        g[c] = r.reindex(pd.MultiIndex.from_arrays([g.game_id, g[side]])).to_numpy()
    d = g[(g.season >= 2009) & g.roof.eq("outdoors") & g.location.eq("Home")].copy()
    have = {p.name for p in W.glob("era5_*.json")}
    d = d[d.gameday.map(lambda x: f"era5_{x}.json" in have)].dropna(subset=["rh", "ra", "lg"])
    d["obs"] = d.game_id.map(wind_table(d, "era5", "wind_speed_10m"))
    test = d[d.season >= 2024]
    d["fc1"] = d.game_id.map(wind_table(test, "prevrun", "wind_speed_10m_previous_day1"))
    out, rows = {}, []
    for s in (2024, 2025, 2026):
        tr = d[(d.season < s)].dropna(subset=["obs"])
        te = d[d.season == s].dropna(subset=["fc1", "obs"])
        for name, cols, test_cols in (("base", ["rh", "ra", "lg"], None),
                                      ("wind", ["rh", "ra", "lg", "obs"], ["rh", "ra", "lg", "fc1"])):
            X = np.c_[np.ones(len(tr)), tr[cols].to_numpy(float)]
            b = np.linalg.lstsq(X, tr.total.to_numpy(float), rcond=None)[0]
            sd = np.std(tr.total - X @ b, ddof=X.shape[1])
            mu = np.c_[np.ones(len(te)), te[test_cols or cols].to_numpy(float)] @ b
            te = te.assign(**{name: crps(te.total.to_numpy(float), mu, np.full(len(te), sd))})
            if name == "wind":
                out[f"wind_coef_{s}"] = float(b[-1])
        rows.append(te)
    t = pd.concat(rows)
    out["forecast_wind_minus_base"] = cluster_test((t.wind - t.base).to_numpy(), t.gameday.to_numpy())
    out["by_season"] = {int(s): float((x.wind - x.base).mean()) for s, x in t.groupby("season")}
    out["n"] = len(t)
    (ROOT / "labs" / "audit" / "phase2" / "int_replicate.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
