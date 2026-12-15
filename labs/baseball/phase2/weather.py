"""MLB-E18: does day-ahead FORECAST weather keep the value of observed weather in the run model?

Run model trained 2016-2021 on the scorer's observed temperature and wind. At test time it is fed the Open-Meteo
previous-runs day-1 forecast, translated to the scorer's scale with a mapping fitted on 2024 only.
Roof state is not known in advance: it is replaced by the venue's share of dome games in earlier seasons.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from apex import RAW, experiment
from labs.baseball.common import OUT, gameinfo, parks, schedule
from labs.baseball.games import ATTR, RETRO_SRC
from labs.baseball.runs import fit_mu, fit_r, long_table, FULL
from labs.baseball.phase2 import data as D

K = 30


def forecast_table():
    frames = []
    for f in sorted((RAW / "mlb" / "forecast_prev_day1").glob("*.json")):
        season, venue = f.stem.split("_")
        js = json.loads(f.read_text())
        h = js["hourly"]
        frames.append(pd.DataFrame({"season": int(season), "venue_id": venue, "local": pd.to_datetime(h["time"]),
                                    "f_temp": h["temperature_2m_previous_day1"],
                                    "f_speed": h["wind_speed_10m_previous_day1"],
                                    "f_dir": h["wind_direction_10m_previous_day1"],
                                    "offset": js["utc_offset_seconds"]}))
    return pd.concat(frames, ignore_index=True)


def game_weather():
    s = schedule().query("season >= 2016").copy()
    s["number"] = np.where(s.double != "N", s.game_number, 0)
    g = gameinfo()[["gid", "date", "hometeam", "number", "temp", "wind_out", "sky"]]
    s = s.merge(g, on=["date", "hometeam", "number"], how="inner")
    s["dome"] = (s.sky == "dome").astype(float)
    share = s.groupby(["venue_id", "season"]).dome.agg(["sum", "size"])
    prior = {}
    for v, y in set(zip(s.venue_id, s.season)):
        past = [share.loc[(v, z)] for z in range(y - 3, y) if (v, z) in share.index]
        n = sum(p["size"] for p in past)
        prior[(v, y)] = sum(p["sum"] for p in past) / n if n else 0.0
    s["p_dome"] = [prior[t] for t in zip(s.venue_id, s.season)]
    s = s.merge(parks()[["season", "venue_id", "azimuth_deg", "roof_type"]], on=["season", "venue_id"], how="left")
    w = forecast_table()
    off = w.groupby(["season", "venue_id"]).offset.first().reset_index()
    s = s.merge(off, on=["season", "venue_id"], how="left")
    utc = pd.to_datetime(s.game_time).dt.tz_localize(None)
    s["local"] = (utc + pd.to_timedelta(s.offset.fillna(0), unit="s") + pd.Timedelta("1h")).dt.floor("h")
    s = s.merge(w.drop(columns="offset"), on=["season", "venue_id", "local"], how="left")
    # wind component blowing toward centre field (meteorological direction is where it comes FROM)
    s["f_out"] = s.f_speed * np.cos(np.radians(s.f_dir + 180 - s.azimuth_deg))
    return s.drop_duplicates("gid").set_index("gid")


def translate(w):
    """Map raw forecast to the scorer's scale (fit: 2024 outdoor games), then average over the unknown roof state."""
    fit = w[(w.season == 2024) & (w.dome == 0) & w.f_temp.notna() & w.temp.notna() & w.f_out.notna()]
    bt, at = np.polyfit(fit.f_temp, fit.temp, 1)
    bw, aw = np.polyfit(fit.f_out, fit.wind_out, 1)
    closed = w[(w.dome == 1) & (w.season <= 2021)].temp.mean()
    out_t = at + bt * w.f_temp
    out_w = aw + bw * w.f_out
    w["fc_temp"] = (1 - w.p_dome) * out_t + w.p_dome * closed
    w["fc_wind"] = (1 - w.p_dome) * out_w
    miss = w.f_temp.isna() | w.azimuth_deg.isna()
    w.loc[miss, ["fc_temp", "fc_wind"]] = [70.0, 0.0]
    return {"temp_slope": float(bt), "temp_intercept": float(at), "wind_slope": float(bw), "wind_intercept": float(aw),
            "closed_roof_temp": float(closed), "n_calibration": int(len(fit))}


def main():
    d = long_table()
    d = d[d.split != "warmup"].reset_index(drop=True)
    w = game_weather()
    mapping = translate(w)
    y = d.y.to_numpy(float)
    tr = (d.season <= 2021).to_numpy()
    sel = d.season >= 2024
    mu_obs, glm = fit_mu(d, FULL, tr)
    mu_none, _ = fit_mu(d, [c for c in FULL if c not in ("temp", "wind")], tr)

    def with_weather(temp, wind):
        x = d.copy()
        x.loc[sel, "temp"] = x.gid[sel].map(temp).fillna(70.0).to_numpy() - 70.0
        x.loc[sel, "wind"] = x.gid[sel].map(wind).fillna(0.0).to_numpy()
        X = np.column_stack([np.ones(len(x))] + [x[c].to_numpy(float) for c in FULL])
        return np.exp(X @ glm.params.to_numpy() + x.lg.to_numpy())

    raw_t = w.f_temp.where(w.sky != "dome", 72.0)
    mus = {"none": mu_none, "observed": mu_obs, "forecast": with_weather(w.fc_temp, w.fc_wind),
           "forecast_temp_only": with_weather(w.fc_temp, w.fc_wind * 0),
           "forecast_raw_uncalibrated": with_weather((1 - w.p_dome) * w.f_temp + w.p_dome * 72,
                                                     (1 - w.p_dome) * w.f_out)}
    del raw_t
    out = pd.DataFrame({"event_id": d.gid + "-" + d.side, "event_time": d.date, "season": d.season,
                        "split": np.where(d.season == 2024, "val", "test"), "y": np.minimum(y, K - 1)})
    models = {}
    for name, mu in mus.items():
        r = fit_r(y[tr], (mu_none if name == "none" else mu_obs)[tr])
        pmf = nbinom.pmf(np.arange(K)[None, :], r, (r / (r + mu))[:, None])
        pmf[:, -1] += np.maximum(1 - pmf.sum(1), 0)
        out[f"pmf__{name}"] = list((pmf / pmf.sum(1, keepdims=True)).astype("float32"))
        models[name] = {"description": f"NegBin runs GLM, weather input: {name}", "complexity": "low",
                        "params": {"dispersion_r": r, "mapping": mapping if name == "forecast" else {}}}
    out = out[d.season >= 2024]
    experiment.save({
        "id": "MLB-E18", "phase": 2, "agent": "apex-baseball", "sport": "mlb",
        "title": "Team runs: day-ahead forecast weather versus observed weather", "hypothesis_ids": ["MLB-H23"],
        "task": "count",
        "dataset": {"sources": [RETRO_SRC, "Open-Meteo previous-runs API (day-1 lead), CC BY 4.0",
                                "MLB Stats API schedule; sportsdataverse mlb_parks (azimuth)"], "attribution": ATTR,
                    "n_train": int(tr.sum()), "n_val": int((out.split == "val").sum()),
                    "n_test": int((out.split == "test").sum()), "train_period": "2016-2021 (observed weather)",
                    "val_period": "2024 (forecast mapping)", "test_period": "2025-2026",
                    "forecast_missing_share": float(w[w.season >= 2024].f_temp.isna().mean())},
        "models": models, "baseline": "none", "primary": "forecast",
        "ablations": [{"removed": "wind", "model": "forecast_temp_only", "note": ""},
                      {"removed": "calibration", "model": "forecast_raw_uncalibrated", "note": ""},
                      {"added": "observed weather (upper bound)", "model": "observed", "note": ""}],
        "status": "Preliminary", "interpretation": "Retention of weather value under a day-ahead forecast.",
        "weaknesses": "Test seasons seen in Phase I. Team/starter features as in MLB-E02 (actual starter). 10 m grid "
                      "wind, not in-stadium. previous_day1 is the run about 24 h before, not a specific publication "
                      "time. Roof state averaged over earlier seasons.",
        "next_action": "Archive live forecasts prospectively in 2027.",
        "run_command": "uv run python -m labs.baseball.phase2.download && uv run python -m "
                       "labs.baseball.phase2.weather"}, out)
    # forecast skill against the scorer's readings, outdoor games 2025-2026
    m = w[(w.season >= 2025) & (w.dome == 0) & w.f_temp.notna()]
    skill = {"n": int(len(m)), "temp_rmse": float(np.sqrt(np.mean((m.fc_temp - m.temp) ** 2))),
             "temp_corr": float(np.corrcoef(m.fc_temp, m.temp.fillna(70))[0, 1]),
             "wind_out_rmse": float(np.sqrt(np.mean((m.fc_wind - m.wind_out) ** 2))),
             "wind_out_corr": float(np.corrcoef(m.fc_wind, m.wind_out)[0, 1]),
             "wind_out_sd": float(m.wind_out.std()), "mapping": mapping}
    D.OUT2.mkdir(parents=True, exist_ok=True)
    json.dump(skill, open(D.OUT2 / "weather_skill.json", "w"), indent=1)
    print(skill)


if __name__ == "__main__":
    main()
