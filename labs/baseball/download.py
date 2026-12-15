"""Download all baseball inputs through apex.data.fetch (cached, provenance recorded)."""
import time

import requests

from apex.data import fetch

YEARS = range(2015, 2027)
RETRO = ("Retrosheet free use; required notice: 'The information used here was obtained free of charge from and is "
         "copyrighted by Retrosheet. Interested parties may contact Retrosheet at 20 Sunset Rd., Newark, DE 19711.'")
SDV = "Public GitHub release asset of sportsdataverse-data; underlying data MLB Advanced Media (terms apply)"
MLBAM = "MLB Advanced Media terms (http://gdx.mlb.com/components/copyright.txt); non-commercial research"
BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"


def main():
    for y in YEARS:
        fetch(f"https://www.retrosheet.org/downloads/{y}/{y}csvs.zip", f"retrosheet/{y}csvs.zip",
              "mlb", "Retrosheet season CSVs", RETRO, pause=1.0)
    for y in YEARS:
        fetch(f"{BASE}/mlb_statcast/mlb_statcast_{y}.parquet", f"statcast/{y}.parquet",
              "mlb", "sportsdataverse-data mlb_statcast (Baseball Savant)", SDV, pause=1.0)
    fetch(f"{BASE}/mlb_parks/mlb_park_dimensions.parquet", "parks/mlb_park_dimensions.parquet",
          "mlb", "sportsdataverse-data mlb_parks (MLB Stats API venues)", SDV)
    fetch("https://statsapi.mlb.com/api/v1/teams?sportId=1&season=2026", "statsapi/teams_2026.json",
          "mlb", "MLB Stats API teams", MLBAM)
    for y in YEARS:
        fetch(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={y}&gameType=R",
              f"statsapi/schedule_{y}.json", "mlb", "MLB Stats API schedule", MLBAM, pause=1.0)
    weather()


def weather():
    """Hourly pressure/humidity/temperature per venue-season from the Open-Meteo archive (local time)."""
    from labs.baseball.common import parks, schedule
    s = schedule().query("season >= 2016")
    n = s.groupby(["season", "venue_id"]).size().reset_index(name="n").query("n >= 3")
    n = n.merge(parks()[["season", "venue_id", "latitude", "longitude"]], on=["season", "venue_id"])
    for r in n.dropna().itertuples():
        url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={r.latitude:.4f}&longitude={r.longitude:.4f}"
               f"&start_date={r.season}-03-15&end_date={r.season}-10-05"
               "&hourly=temperature_2m,relative_humidity_2m,surface_pressure&timezone=auto")
        for attempt in range(40):
            try:
                fetch(url, f"weather/{r.season}_{r.venue_id}.json", "mlb", "Open-Meteo historical archive",
                      "CC BY 4.0 (open-meteo.com), free non-commercial API", pause=2.0)
                break
            except requests.HTTPError as e:
                if e.response.status_code != 429:
                    raise
                print("rate limited; waiting", r.season, r.venue_id, flush=True)
                time.sleep(120)
        else:
            print("gave up", r.season, r.venue_id)


if __name__ == "__main__":
    main()
