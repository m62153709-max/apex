"""INT-E05: forecast vs reanalysis-observed weather for NFL totals. Preregistered in intelligence_phase2_prereg.md.

uv run python -m labs.intelligence.phase2.weather_totals
"""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from apex import RAW, metrics as M
from apex.data import fetch

from .common import compare, save

COORDS = {"BAL00": (39.278, -76.623), "BOS00": (42.091, -71.264), "BUF00": (42.774, -78.787), "CAR00": (35.226, -80.853),
          "CHI98": (41.862, -87.617), "CIN00": (39.096, -84.516), "CLE00": (41.506, -81.699), "DEN00": (39.744, -105.020),
          "GNB00": (44.501, -88.062), "JAX00": (30.324, -81.638), "KAN00": (39.049, -94.484), "LAX97": (33.864, -118.261),
          "LAX99": (34.014, -118.288), "MIA00": (25.958, -80.239), "MIN98": (44.976, -93.225), "NAS00": (36.166, -86.771),
          "NYC00": (40.812, -74.077), "NYC01": (40.814, -74.074), "OAK00": (37.752, -122.201), "PHI00": (39.901, -75.168),
          "PIT00": (40.447, -80.016), "SDG00": (32.783, -117.120), "SEA00": (47.595, -122.332), "SFO00": (37.714, -122.386),
          "SFO01": (37.403, -121.970), "TAM00": (27.976, -82.503), "WAS00": (38.908, -76.865)}
VARS = ["temperature_2m", "precipitation", "wind_speed_10m"]
UNITS = "&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=UTC"
TRAIN, VAL, TEST = range(2009, 2022), range(2022, 2024), range(2024, 2027)
SETS = {"wind": ["wind"], "wind_excess": ["wind", "wind12"], "wind_precip_cold": ["wind", "precip", "cold"]}


def load():
    p = fetch("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", "intelligence/games.csv",
              "nfl", "nflverse/nfldata", "nflverse (CC-BY 4.0)")
    g = pd.read_csv(p)
    g = g[(g.season >= 2008) & g.total.notna()].copy()
    g["kickoff"] = (pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"))
                    .dt.tz_localize("America/New_York").dt.tz_convert("UTC"))
    g["outdoor"] = g.roof.eq("outdoors") & g.location.eq("Home") & g.stadium_id.isin(COORDS)
    g = g.drop(columns=["wind", "temp"])  # stadium observations are not used; avoid name clashes
    return g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)


def weather(games, kind):
    """{game_id: {column: kickoff-window value}}. One multi-location request per game date."""
    out = {}
    for date, d in games.groupby("gameday"):
        ids = sorted(d.stadium_id.unique())
        end = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if kind == "era5":
            host, hourly = "https://archive-api.open-meteo.com/v1/archive", VARS
        else:
            host = "https://previous-runs-api.open-meteo.com/v1/forecast"
            hourly = [f"{v}_previous_day{k}" for v, k in itertools.product(VARS, (1, 3))]
        url = (f"{host}?latitude={','.join(str(COORDS[i][0]) for i in ids)}"
               f"&longitude={','.join(str(COORDS[i][1]) for i in ids)}&start_date={date}&end_date={end}"
               f"&hourly={','.join(hourly)}{UNITS}")
        p = fetch(url, f"phase2_wx/{kind}_{date}.json", "nfl", "open-meteo", "CC-BY 4.0", pause=0.15)
        j = json.loads(p.read_text())
        j = dict(zip(ids, j if isinstance(j, list) else [j]))
        for x in d.itertuples():
            h = pd.DataFrame(j[x.stadium_id]["hourly"])
            t = pd.to_datetime(h.time, utc=True)
            w = h[(t >= x.kickoff.floor("h")) & (t < x.kickoff.floor("h") + pd.Timedelta(hours=4))]
            rec = {}
            for suf in ([""] if kind == "era5" else ["_previous_day1", "_previous_day3"]):
                v = w[[c + suf for c in VARS]].astype(float)
                if len(v) == 4 and v.notna().all().all():
                    tag = "" if kind == "era5" else suf[-1]
                    wind = v["wind_speed_10m" + suf].mean()
                    rec.update({"wind" + tag: wind, "wind12" + tag: max(wind - 12, 0),
                                "precip" + tag: v["precipitation" + suf].sum(),
                                "cold" + tag: max(40 - v["temperature_2m" + suf].mean(), 0)})
            out[x.game_id] = rec
    return out


def ratings(g, hl, carry):
    """Pre-game EW points for/against (relative to the league level) and the league level."""
    a = 1 - 0.5 ** (1 / hl)
    state, lg, season, rows = {}, 21.5, None, []
    for x in g.itertuples():
        if x.season != season:
            state = {t: (carry * f, carry * ag) for t, (f, ag) in state.items()}
            season = x.season
        h, v = state.get(x.home_team, (0.0, 0.0)), state.get(x.away_team, (0.0, 0.0))
        rows.append((h[0], h[1], v[0], v[1], lg))
        for team, s, pf, pa in ((x.home_team, h, x.home_score, x.away_score), (x.away_team, v, x.away_score, x.home_score)):
            state[team] = (s[0] + a * (pf - lg - s[0]), s[1] + a * (pa - lg - s[1]))
        lg += 0.008 * (x.total / 2 - lg)
    return pd.DataFrame(rows, columns=["h_pf", "h_pa", "a_pf", "a_pa", "lg"], index=g.index)


BASE = ["h_pf", "h_pa", "a_pf", "a_pa", "lg", "week", "playoff"]


def walk(d, cols, seasons, test_cols=None):
    """Fit on all earlier seasons (observed-weather columns), predict each season with test_cols."""
    mu, sd = pd.Series(np.nan, d.index), pd.Series(np.nan, d.index)
    for s in seasons:
        tr, te = d[(d.season < s) & (d.season >= TRAIN[0])], d[d.season == s]
        m = Ridge(alpha=5.0).fit(tr[cols].to_numpy(float), tr.total)
        sd[te.index] = np.std(tr.total - m.predict(tr[cols].to_numpy(float)), ddof=len(cols) + 1)
        mu[te.index] = m.predict(te[test_cols or cols].to_numpy(float))
    return mu, sd


def main():
    g = load()
    g["playoff"] = g.game_type.ne("REG").astype(float)
    o = g[g.outdoor & (g.season >= TRAIN[0])]
    obs = weather(o, "era5")
    fc = weather(o[o.season.isin(TEST)], "prevrun")
    w = pd.DataFrame.from_dict({k: {**v, **fc.get(k, {})} for k, v in obs.items()}, orient="index")

    def table(hl, carry):
        d = g.join(ratings(g, hl, carry))
        return d[d.outdoor & (d.season >= TRAIN[0])].join(w, on="game_id").dropna(subset=["wind"])

    def valloss(d, cols):
        mu, sd = walk(d, cols, VAL)
        v = d.season.isin(VAL)
        return float(np.mean(M.crps_gaussian_each(d.total[v], mu[v], sd[v])))

    base = {(hl, c): valloss(table(hl, c), BASE) for hl, c in itertools.product([4, 8, 16, 32], [0.3, 0.5, 0.7])}
    hl, carry = min(base, key=base.get)
    d = table(hl, carry)
    sets = {k: valloss(d, BASE + v) for k, v in SETS.items()}
    chosen = min(sets, key=sets.get)
    wx = SETS[chosen]
    print("baseline", hl, carry, base[hl, carry], "weather sets", sets, "chosen", chosen)

    n_outdoor = int(d.season.isin(TEST).sum())
    preds = []
    mub, sdb = walk(d, BASE, [*VAL, *TEST])
    muo, sdo = walk(d, BASE + wx, [*VAL, *TEST])
    fcols = {k: BASE + [c + k for c in wx] for k in ("1", "3")}
    need = [c + k for k in ("1", "3") for c in wx]
    for split, mask in (("val", d.season.isin(VAL)), ("test", d.season.isin(TEST) & d[need].notna().all(axis=1))):
        p = pd.DataFrame({"event_id": d.game_id, "event_time": d.kickoff, "season": d.season, "split": split,
                          "y": d.total.astype(float), "mu__ratings": mub, "sigma__ratings": sdb,
                          "mu__observed_weather": muo, "sigma__observed_weather": sdo})
        for k, name in (("1", "forecast_day1"), ("3", "forecast_day3")):
            if split == "test":
                mu, sd = walk(d.fillna({c: 0.0 for c in need}), BASE + wx, TEST, fcols[k])
                p["mu__" + name], p["sigma__" + name] = mu, sd
            else:  # no day-ahead forecasts exist for these seasons; reanalysis stands in (documented)
                p["mu__" + name], p["sigma__" + name] = muo, sdo
        p["mu__close_benchmark"] = d.total_line.astype(float)
        v = d.season.isin(VAL)
        p["sigma__close_benchmark"] = float(np.std(d.total[v] - d.total_line[v]))
        preds.append(p[mask])
    preds = pd.concat(preds, ignore_index=True)
    t = preds[preds.split == "test"]
    corr = d[d.season.isin(TEST)][["wind", "wind1", "wind3"]].dropna()
    secondary = {"observed_minus_ratings": compare(t, "observed_weather", "ratings", "continuous"),
                 "day3_minus_ratings": compare(t, "forecast_day3", "ratings", "continuous"),
                 "day1_minus_observed": compare(t, "forecast_day1", "observed_weather", "continuous"),
                 "close_minus_ratings": compare(t, "close_benchmark", "ratings", "continuous"),
                 "wind_mae_day1_vs_era5": round(float((corr.wind1 - corr.wind).abs().mean()), 2),
                 "wind_mae_day3_vs_era5": round(float((corr.wind3 - corr.wind).abs().mean()), 2),
                 "test_games_outdoor": n_outdoor, "test_games_with_forecast": len(t)}
    for s in TEST:
        secondary[f"season_{s}"] = compare(t[t.season == s], "forecast_day1", "ratings", "continuous")
    last = d[d.season < 2027]
    coef = dict(zip(wx, Ridge(alpha=5.0).fit(last[BASE + wx], last.total).coef_[len(BASE):].round(3).tolist()))
    secondary["points_per_unit_all_data"] = coef
    print(secondary)
    meta = {
        "id": "INT-E05", "sport": "NFL", "title": "Day-ahead weather forecasts vs observed weather for NFL totals",
        "hypothesis_ids": ["INT-H09"], "task": "continuous",
        "dataset": {"sources": ["nflverse games.csv", "Open-Meteo ERA5 archive", "Open-Meteo previous-runs API"],
                    "n_train": int(d.season.isin(TRAIN).sum()), "n_val": int((preds.split == "val").sum()),
                    "n_test": len(t), "train_period": "2009-2021", "val_period": "2022-2023",
                    "test_period": "2024-2026 (to date)", "secondary": secondary},
        "models": {"ratings": {"description": "ridge on EW points for/against, league level, week, playoff",
                               "params": {"half_life": hl, "carry": carry}, "complexity": len(BASE)},
                   "observed_weather": {"description": f"ratings + {wx} from ERA5 (hindsight)", "params": {}, "complexity": len(BASE) + len(wx)},
                   "forecast_day1": {"description": "same coefficients applied to forecasts issued about 24h+ before", "params": {}, "complexity": len(BASE) + len(wx)},
                   "forecast_day3": {"description": "same, about 72h+ before", "params": {}, "complexity": len(BASE) + len(wx)},
                   "close_benchmark": {"description": "closing total, benchmark only", "params": {}, "complexity": 0}},
        "baseline": "ratings", "primary": "forecast_day1",
        "ablations": [{"added": "observed (reanalysis) weather", "model": "observed_weather", "note": "upper bound"},
                      {"added": "3-day-ahead forecast", "model": "forecast_day3", "note": ""}],
        "weaknesses": "coefficients are learned on reanalysis weather and applied to forecasts (different error and "
                      "bias); validation forecasts are reanalysis stand-ins; previous-runs values are stitched by lead "
                      "time, not one archived forecast run; stadium coordinates approximate; baseline has no QB or "
                      "injury information; football lab has used observed weather for these seasons.",
        "next_action": "score archived live forecasts from data/processed/pregame/weather.jsonl",
        "run_command": "uv run python -m labs.intelligence.phase2.weather_totals",
    }
    save(meta, preds, -0.05)


if __name__ == "__main__":
    main()
