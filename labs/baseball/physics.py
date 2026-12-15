"""MLB-E06/E07: batted-ball home-run probability and fly-ball distance; do air density and wind add value?"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from apex import SEED, experiment, metrics as M
from labs.baseball.common import OUT, RAWB, gameinfo, parks, schedule
from labs.baseball.games import ATTR

SC_COLS = ["game_pk", "game_type", "type", "events", "des", "launch_speed", "launch_angle", "hit_distance_sc",
           "hc_x", "hc_y", "stand"]
FENCE = {"left_line_ft": -45, "left_ft": -33, "left_center_ft": -22, "center_ft": 0, "right_center_ft": 22,
         "right_ft": 33, "right_line_ft": 45}
SOURCES = ["sportsdataverse-data mlb_statcast 2016-2026 (Baseball Savant)", "Retrosheet gameinfo (temp, wind)",
           "Open-Meteo archive (pressure, humidity)", "MLB Stats API schedule", "sportsdataverse mlb_parks"]
GEOM = ["ev", "la", "phi", "pull", "fence"]
SETS = {"ev_la": ["ev", "la"], "geom": GEOM, "geom_temp": GEOM + ["temp"], "geom_air": GEOM + ["rho"],
        "geom_wind": GEOM + ["wind_along", "wind_cross"], "geom_air_wind": GEOM + ["rho", "wind_along", "wind_cross"],
        "geom_park": GEOM + ["park_code"], "geom_park_air_wind": GEOM + ["park_code", "rho", "wind_along", "wind_cross"]}


def weather_table():
    frames = []
    for f in sorted((RAWB / "weather").glob("*.json")):
        season, venue = f.stem.split("_")
        js = json.loads(f.read_text())
        h = js["hourly"]
        frames.append(pd.DataFrame({"season": int(season), "venue_id": venue, "local": pd.to_datetime(h["time"]),
                                    "om_temp_c": h["temperature_2m"], "rh": h["relative_humidity_2m"],
                                    "press": h["surface_pressure"], "offset": js["utc_offset_seconds"]}))
    return pd.concat(frames, ignore_index=True)


def game_env():
    s = schedule().query("season >= 2016").copy()
    p = parks()[["season", "venue_id", "retro_park_id", "elevation_ft"] + list(FENCE)]
    s = s.merge(p, on=["season", "venue_id"], how="left")
    s["number"] = np.where(s.double != "N", s.game_number, 0)
    g = gameinfo()[["date", "hometeam", "number", "temp", "wind_deg", "windspeed", "sky"]]
    s = s.merge(g, on=["date", "hometeam", "number"], how="left")
    w = weather_table()
    off = w.groupby(["season", "venue_id"]).offset.first().reset_index()
    s = s.merge(off, on=["season", "venue_id"], how="left")
    utc = pd.to_datetime(s.game_time).dt.tz_localize(None)
    s["local"] = (utc + pd.to_timedelta(s.offset.fillna(0), unit="s") + pd.Timedelta("1h")).dt.floor("h")
    s = s.merge(w.drop(columns="offset"), on=["season", "venue_id", "local"], how="left")
    dome = s.sky == "dome"
    temp_f = s.temp.fillna(s.om_temp_c * 9 / 5 + 32).fillna(72.0)
    tc = (temp_f - 32) * 5 / 9
    rh = np.where(dome, 50.0, s.rh.fillna(55.0))
    std_press = 1013.25 * (1 - 2.25577e-5 * s.elevation_ft.fillna(500) * 0.3048) ** 5.25588
    press = s.press.fillna(std_press)
    pv = rh / 100 * 611.21 * np.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))
    s["rho"] = (press * 100 - pv) / (287.058 * (tc + 273.15)) + pv / (461.495 * (tc + 273.15))
    s["temp_f"] = temp_f
    s["has_om"] = s.press.notna()
    s["speed"] = np.where(dome, 0.0, s.windspeed.fillna(0.0))
    s.loc[s.wind_deg.isna(), "speed"] = 0.0
    s["wdeg"] = s.wind_deg.fillna(0.0)
    return s


def batted_balls():
    frames = []
    for y in range(2016, 2027):
        d = pd.read_parquet(RAWB / "statcast" / f"{y}.parquet", columns=SC_COLS,
                            filters=[("type", "==", "X"), ("game_type", "==", "R")])
        d = d.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"])
        d = d[~d.des.fillna("").str.contains("bunt", case=False)].drop(columns="des")
        frames.append(d.assign(season=y))
    b = pd.concat(frames, ignore_index=True)
    b["game_pk"] = b.game_pk.astype("int64")
    env = game_env()
    n0 = len(b)
    b = b.merge(env.drop(columns="season"), on="game_pk", how="inner")
    phi = np.degrees(np.arctan2(b.hc_x.astype(float) - 125.42, 198.27 - b.hc_y.astype(float)))
    b["phi"] = np.clip(phi, -60, 60)
    b["pull"] = b.phi * np.where(b.stand == "L", 1, -1)
    ang = np.array(list(FENCE.values()), float)
    fences = b[list(FENCE)].astype(float).to_numpy()
    codes, uniq = pd.factorize(pd.Series([tuple(np.nan_to_num(r, nan=-1)) for r in fences]))
    dist = np.full(len(b), np.nan)
    ph = np.clip(b.phi.to_numpy(), -45, 45)
    for i, row in enumerate(uniq):
        row = np.array(row)
        ok = row > 0
        if ok.sum() >= 3:
            m = codes == i
            dist[m] = np.interp(ph[m], ang[ok], row[ok])
    b["fence"] = dist
    b["ev"] = b.launch_speed.astype(float); b["la"] = b.launch_angle.astype(float)
    b["temp"] = b.temp_f
    b["wind_along"] = b.speed * np.cos(np.radians(b.wdeg - b.phi))
    b["wind_cross"] = b.speed * np.sin(np.radians(b.wdeg - b.phi))
    b["park_code"] = pd.factorize(b.venue_id)[0]
    b = b.sort_values(["date", "game_pk"]).reset_index(drop=True)
    b["event_id"] = b.game_pk.astype(str) + "-" + b.groupby("game_pk").cumcount().astype(str)
    info = {"batted_balls_before_join": n0, "after_join": len(b), "open_meteo_share": float(b.has_om.mean()),
            "retro_temp_share": float(b.temp.notna().mean())}
    return b, info


def split_of(s):
    return np.where(s <= 2022, "train", np.where(s == 2023, "val", "test"))


def booster(kind, cols, X, y, tr, va):
    cls = xgb.XGBClassifier if kind == "clf" else xgb.XGBRegressor
    m = cls(n_estimators=1200, learning_rate=0.05, max_depth=6, min_child_weight=50, subsample=0.8,
            reg_lambda=5.0, early_stopping_rounds=40, eval_metric="logloss" if kind == "clf" else "rmse",
            n_jobs=2, random_state=SEED, tree_method="hist")
    m.fit(X.loc[tr, cols], y[tr], eval_set=[(X.loc[va, cols], y[va])], verbose=False)
    p = m.predict_proba(X[cols])[:, 1] if kind == "clf" else m.predict(X[cols])
    return p, int(m.best_iteration)


def run(b, kind, exp_id, title, y, info):
    split = split_of(b.season.to_numpy())
    tr, va = split == "train", split == "val"
    keep = split != "train"
    out = pd.DataFrame({"event_id": b.event_id[keep], "event_time": b.date[keep], "season": b.season[keep],
                        "split": split[keep], "y": y[keep]})
    models = {}
    for name, cols in SETS.items():
        p, it = booster(kind, cols, b, y, tr, va)
        if kind == "clf":
            out[f"p__{name}"] = np.clip(p[keep], 1e-5, 1 - 1e-5).astype("float32")
        else:
            out[f"mu__{name}"] = p[keep].astype("float32")
            out[f"sigma__{name}"] = np.float32(np.std(y[va] - p[va]))
        models[name] = {"description": "xgboost on " + ", ".join(cols), "params": {"best_iteration": it},
                        "complexity": "medium"}
        print(exp_id, name, it, flush=True)
    out["group__park"] = b.venue_name[keep].to_numpy()
    experiment.save({
        "id": exp_id, "agent": "apex-baseball", "sport": "mlb", "title": title,
        "hypothesis_ids": ["MLB-H11", "MLB-H12", "MLB-H13"], "task": "binary" if kind == "clf" else "continuous",
        "dataset": {"sources": SOURCES, "attribution": ATTR, "n_train": int(tr.sum()), "n_val": int(va.sum()),
                    "n_test": int((split == "test").sum()), "train_period": "2016-2022", "val_period": "2023",
                    "test_period": "2024-2026", "join": info},
        "models": models, "baseline": "geom", "primary": "geom_air_wind",
        "ablations": [{"added": "temperature", "model": "geom_temp"}, {"added": "air density", "model": "geom_air"},
                      {"added": "wind", "model": "geom_wind"}, {"added": "park identity", "model": "geom_park"},
                      {"added": "air+wind on park identity", "model": "geom_park_air_wind"},
                      {"removed": "spray and fences", "model": "ev_la"}],
        "status": "Preliminary", "interpretation": "See research/reports/baseball.md.",
        "weaknesses": "Conditional on contact (EV, LA, spray known only after the ball is hit). Observed game-time "
                      "temperature/wind from one scorer entry per game; wind not measured at ball height; roof state "
                      "inferred from Retrosheet sky=dome; ball construction changed across seasons; Statcast imputes "
                      "some launch data; wall height ignored.",
        "next_action": "Hourly on-field wind, per-season ball drag, wall heights.",
        "run_command": "uv run python -m labs.baseball.physics"}, out)


def effects(f):
    """Interpretable effect sizes: residual of distance from a no-weather model, OLS with game-clustered SE."""
    split = split_of(f.season.to_numpy())
    y = f.hit_distance_sc.astype(float).to_numpy()
    base, _ = booster("reg", GEOM, f, y, split == "train", split == "val")
    res = {}
    for label, cols in (("temp_wind", ["temp", "wind_along"]), ("density_wind", ["rho", "wind_along"])):
        # train-block fit; baseline residuals de-meaned within season to remove ball changes
        out = {}
        for block, mask in (("train", split == "train"), ("test", split == "test")):
            d = f[mask]
            resid = pd.Series(y[mask] - base[mask], index=d.index)
            resid -= resid.groupby(d.season).transform("mean")
            X = d[cols] - d[cols].groupby(d.season).transform("mean")
            m = sm.OLS(resid, X).fit(cov_type="cluster", cov_kwds={"groups": d.game_pk})
            out[block] = {"coef": m.params.to_dict(), "se": m.bse.to_dict(), "n": int(mask.sum())}
        res[label] = out
    return res


def main():
    b, info = batted_balls()
    print(info, flush=True)
    run(b, "clf", "MLB-E06", "Home-run probability from launch data: do air density and wind add value?",
        (b.events == "home_run").astype(float).to_numpy(), info)
    f = b[(b.la.between(15, 45)) & (b.ev >= 90) & (b.hit_distance_sc > 0)].reset_index(drop=True)
    run(f, "reg", "MLB-E07", "Fly-ball distance from launch data: air density and wind",
        f.hit_distance_sc.astype(float).to_numpy(), info)
    eff = effects(f)
    dens = b.groupby("venue_name").rho.mean().sort_values()
    json.dump({"join": info, "effects": eff, "density_by_park_min": dens.head(3).to_dict(),
               "density_by_park_max": dens.tail(3).to_dict(), "density_sd": float(b.rho.std())},
              open(OUT / "physics_results.json", "w"), indent=1)
    print(json.dumps(eff, indent=1))


if __name__ == "__main__":
    main()
