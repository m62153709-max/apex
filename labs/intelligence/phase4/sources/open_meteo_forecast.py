"""Archive Open-Meteo weather FORECASTS for upcoming outdoor NFL games at fixed lead times (forecast-vs-observed evaluation accumulates).

Terms (open-meteo.com/en/terms, read 2026-12-16): free API only for non-commercial use (private/non-profit, no ads/subscriptions, public research
at public institutions); < 10,000 calls/day, 5,000/h, 600/min; data CC BY 4.0 (attribute "Weather data by Open-Meteo.com"). Storing forecasts is not
addressed by the terms (read as allowed). api.open-meteo.com/robots.txt is "Disallow: /" (it serves an API documented for programmatic use; we make
one polite request per stadium per run, honest UA). Classification: OK for private research; publishable as aggregates with attribution.

Design: one request per STADIUM per run (16-day hourly horizon covers all that stadium's games). Issue time = our retrieval time (the API exposes no
model-run time on /v1/forecast; `generationtime_ms` is compute time). Each archived row stores the raw file, the lead in hours, and the nearest fixed
lead bucket (in tolerance or not). Observed weather later comes from the archive API (see observed_url) and the previous-runs API (previous_runs_url).
Raw files: data/raw/nfl/p4/open_meteo_forecast/<home>_<stamp>.json (new dated names). Index: data/processed/intelligence_p4/wx_forecast_archive.jsonl (append-only).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from apex import RAW, PROCESSED
from apex.data import fetch
from labs.football.features import CITY
from labs.intelligence.weather import COORDS as STADIUM_COORDS

LICENSE = "CC-BY-4.0 (Open-Meteo.com); non-commercial free API"
HOURLY = ("temperature_2m,apparent_temperature,relative_humidity_2m,precipitation_probability,precipitation,snowfall,"
          "cloud_cover,wind_speed_10m,wind_gusts_10m,wind_direction_10m")
BUCKETS_H = (120, 72, 48, 24, 12, 6, 3)          # fixed lead times (hours before kickoff)
TOL_H = {120: 6, 72: 6, 48: 4, 24: 3, 12: 2, 6: 1.5, 3: 1.0}
INDEX = PROCESSED / "intelligence_p4" / "wx_forecast_archive.jsonl"
UNIT_ARGS = "&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=UTC"


def coords(team):
    return STADIUM_COORDS.get(team) or CITY[team][:2]


def forecast_url(team, days=16):
    lat, lon = coords(team)
    return f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly={HOURLY}{UNIT_ARGS}&forecast_days={days}"


def observed_url(team, d0, d1):
    lat, lon = coords(team)
    return (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={d0}&end_date={d1}&hourly={HOURLY.replace(',precipitation_probability', '')}{UNIT_ARGS}")


def previous_runs_url(team, d0, d1):
    lat, lon = coords(team)
    v = "temperature_2m_previous_day1,wind_speed_10m_previous_day1,wind_gusts_10m_previous_day1,precipitation_previous_day1"
    return f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&start_date={d0}&end_date={d1}&hourly={v}{UNIT_ARGS}"


def kickoff_utc(gameday, gametime):
    return pd.Timestamp(f"{gameday} {gametime}").tz_localize("America/New_York").tz_convert("UTC")


def upcoming_outdoor(g: pd.DataFrame, now) -> pd.DataFrame:
    """g from nflverse.games(): unplayed, kickoff after `now`, roof not dome/closed (unknown roof is kept)."""
    x = g[~g.completed & ~g.roof.isin(["dome", "closed"])].copy()
    x["kickoff"] = pd.to_datetime([kickoff_utc(a, b) for a, b in zip(x.gameday, x.gametime)], utc=True)
    x = x[x.kickoff > pd.Timestamp(now)]
    x["lead_h"] = (x.kickoff - pd.Timestamp(now)).dt.total_seconds() / 3600
    return x


def nearest_bucket(lead_h):
    b = min(BUCKETS_H, key=lambda k: abs(k - lead_h))
    return b, abs(b - lead_h) <= TOL_H[b]


def window_summary(hourly: dict, kickoff, hours=4) -> dict:
    """Mean/max over the `hours` game hours from the kickoff hour (same window as labs.intelligence.weather)."""
    h = pd.DataFrame(hourly)
    h["t"] = pd.to_datetime(h.time, utc=True)
    k = pd.Timestamp(kickoff).floor("h")
    w = h[(h.t >= k) & (h.t < k + pd.Timedelta(hours=hours))]
    if w.empty:
        return {}
    return {"temp_f": round(float(w.temperature_2m.mean()), 1), "feels_f": round(float(w.apparent_temperature.mean()), 1),
            "wind_mph": round(float(w.wind_speed_10m.mean()), 1), "gust_mph": round(float(w.wind_gusts_10m.max()), 1),
            "precip_prob": int(w.precipitation_probability.max()), "precip_in": round(float(w.precipitation.sum()), 3),
            "snow_in": round(float(w.snowfall.sum()), 3), "humidity": round(float(w.relative_humidity_2m.mean()), 1),
            "cloud": round(float(w.cloud_cover.mean()), 1), "wind_dir": round(float(w.wind_direction_10m.mean()), 0)}


def already(index_path=INDEX):
    if not Path(index_path).exists():
        return set()
    return {(r["game_id"], r["lead_bucket_h"]) for r in map(json.loads, Path(index_path).read_text().splitlines())
            if r.get("in_tolerance")}


def build_rows(games: pd.DataFrame, raw_by_team: dict, now, done=frozenset()):
    """raw_by_team {home_team: (path, parsed_json)}. Returns index rows; in-tolerance rows skipped if (game, bucket) already archived."""
    rows = []
    for x in games.itertuples():
        b, ok = nearest_bucket(x.lead_h)
        if ok and (x.game_id, b) in done:
            continue
        path, j = raw_by_team[x.home]
        s = window_summary(j["hourly"], x.kickoff)
        if not s:
            continue
        rows.append({"game_id": x.game_id, "home": x.home, "stadium": x.stadium, "kickoff_utc": x.kickoff.isoformat(),
                     "retrieved_at": pd.Timestamp(now).isoformat(), "lead_h": round(float(x.lead_h), 2), "lead_bucket_h": b,
                     "in_tolerance": bool(ok), "raw": str(Path(path).relative_to(RAW.parent.parent)) if str(path).startswith(str(RAW.parent.parent)) else str(path),
                     "lat": j.get("latitude"), "lon": j.get("longitude"), "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)", **s})
    return rows


def run(g: pd.DataFrame, now=None, horizon_days=16, index_path=INDEX, only_due=False):
    """One request per stadium. only_due=True fetches only stadiums with a game inside a fixed-lead tolerance window (scheduled use);
    default archives every upcoming game at its current lead (first run)."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    up = upcoming_outdoor(g, now)
    up = up[up.lead_h <= horizon_days * 24 - 12]
    done = already(index_path)
    if only_due:
        up = up[[nearest_bucket(l)[1] and (gid, nearest_bucket(l)[0]) not in done for gid, l in zip(up.game_id, up.lead_h)]]
    raw = {}
    for team in sorted(up.home.unique()):
        p = fetch(forecast_url(team, horizon_days), f"p4/open_meteo_forecast/{team}_{now:%Y%m%dT%H%MZ}.json", "nfl",
                  "Open-Meteo forecast API", LICENSE, pause=1.0)
        raw[team] = (p, json.loads(p.read_text()))
    rows = build_rows(up, raw, now, done)
    if rows:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        with open(index_path, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return rows


if __name__ == "__main__":
    from labs.football.phase4.sources import nflverse as N
    games_csv = sorted((RAW / "nfl" / "p4" / "nflverse").glob("schedules__games__*.csv"))[-1]
    out = run(N.games(games_csv))
    print(f"archived {len(out)} forecast rows for {len({r['home'] for r in out})} stadiums")
    for r in out:
        print({k: r[k] for k in ("game_id", "lead_h", "lead_bucket_h", "in_tolerance", "temp_f", "wind_mph", "gust_mph", "precip_prob")})
