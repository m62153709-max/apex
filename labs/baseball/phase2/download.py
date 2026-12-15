"""Phase II inputs: Chadwick id register and Open-Meteo day-ahead (previous-runs) forecasts."""
import time

import requests

from apex.data import fetch
from labs.baseball.common import parks, schedule

CHAD = "https://raw.githubusercontent.com/chadwickbureau/register/master/data/people-{}.csv"
VARS = ("temperature_2m_previous_day1,wind_speed_10m_previous_day1,wind_direction_10m_previous_day1,"
        "temperature_2m")


def register():
    for c in "0123456789abcdef":
        fetch(CHAD.format(c), f"register/people-{c}.csv", "mlb", "Chadwick Baseball Bureau register",
              "Open Data Commons Attribution License (chadwickbureau/register)")


def forecasts():
    s = schedule().query("season >= 2024")
    n = s.groupby(["season", "venue_id"]).size().reset_index(name="n").query("n >= 3")
    n = n.merge(parks()[["season", "venue_id", "latitude", "longitude"]], on=["season", "venue_id"]).dropna()
    for r in n.itertuples():
        url = (f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={r.latitude:.4f}"
               f"&longitude={r.longitude:.4f}&start_date={r.season}-03-15&end_date={r.season}-09-30"
               f"&hourly={VARS}&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto")
        for _ in range(8):
            try:
                fetch(url, f"forecast_prev_day1/{r.season}_{r.venue_id}.json", "mlb",
                      "Open-Meteo previous-runs API (day-1 lead forecast)",
                      "CC BY 4.0 (open-meteo.com), free non-commercial API", pause=1.5)
                break
            except requests.HTTPError as e:
                if e.response.status_code != 429:
                    raise
                print("rate limited", r.season, r.venue_id, e.response.text[:200], flush=True)
                time.sleep(65)
        else:
            print("gave up", r.season, r.venue_id)
    print(len(n), "venue-seasons requested")


if __name__ == "__main__":
    register()
    forecasts()
