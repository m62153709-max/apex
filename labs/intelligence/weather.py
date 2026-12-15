"""Open-Meteo forecasts at kickoff for upcoming outdoor NFL games (unvalidated signal)."""
import json
from datetime import datetime, timezone
import pandas as pd
from apex import RAW, PROCESSED
from apex.data import fetch

COORDS = {"JAX": (30.324, -81.638), "PHI": (39.901, -75.168), "BUF": (42.774, -78.787), "CAR": (35.226, -80.853),
          "GB": (44.501, -88.062), "NYG": (40.814, -74.074), "PIT": (40.447, -80.016), "TB": (27.976, -82.503),
          "TEN": (36.166, -86.771), "WAS": (38.908, -76.865), "KC": (39.049, -94.484)}

def main():
    g = pd.read_csv(RAW / "nfl" / "intelligence" / "games.csv")
    g = g[(g.season == 2026) & g.week.isin([14, 15]) & g.home_score.isna() & g.roof.eq("outdoors")]
    now = datetime.now(timezone.utc)
    out = []
    for x in g.itertuples():
        kick = pd.Timestamp(f"{x.gameday} {x.gametime}").tz_localize("America/New_York").tz_convert("UTC")
        if kick <= now:
            continue
        lat, lon = COORDS[x.home_team]
        url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_2m,"
               "precipitation_probability,precipitation,wind_speed_10m,wind_gusts_10m,snowfall"
               "&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=UTC&forecast_days=12")
        p = fetch(url, f"intelligence/feed/wx_{x.game_id}_{now:%Y%m%dT%H%MZ}.json", "nfl", "open-meteo", "CC-BY 4.0")
        h = pd.DataFrame(json.loads(p.read_text())["hourly"])
        h["t"] = pd.to_datetime(h.time, utc=True)
        w = h[(h.t >= kick.floor("h")) & (h.t < kick.floor("h") + pd.Timedelta(hours=4))]
        out.append({"game_id": x.game_id, "kickoff": kick.isoformat(), "stadium": x.stadium, "url": url,
                    "retrieved_at": datetime.now(timezone.utc).isoformat(), "temp_f": round(w.temperature_2m.mean()),
                    "wind_mph": round(w.wind_speed_10m.mean()), "gust_mph": round(w.wind_gusts_10m.max()),
                    "precip_prob": int(w.precipitation_probability.max()), "precip_in": round(float(w.precipitation.sum()), 2),
                    "snow": round(float(w.snowfall.sum()), 2), "lead_days": round((kick - now).total_seconds() / 86400, 1)})
    PROCESSED.mkdir(exist_ok=True, parents=True)
    (PROCESSED / "intelligence_weather.json").write_text(json.dumps(out, indent=1))
    for r in out:
        print({k: v for k, v in r.items() if k not in ("url", "retrieved_at", "stadium")})

if __name__ == "__main__":
    main()
