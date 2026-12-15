"""Download all basketball source files through apex.data.fetch (cached, provenance recorded)."""
from apex.data import fetch

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SOURCE = "sportsdataverse-data releases (ESPN-derived box scores/schedules)"
LICENSE = "CC-BY-4.0 (sportsdataverse-data repository licence); underlying facts from ESPN"

SETS = [
    ("nba", "espn_nba_team_boxscores", "team_box_{}.parquet", range(2004, 2028)),
    ("nba", "espn_nba_player_boxscores", "player_box_{}.parquet", range(2004, 2028)),
    ("nba", "espn_nba_schedules", "nba_schedule_{}.parquet", range(2004, 2028)),
    ("ncaam", "espn_mens_college_basketball_team_boxscores", "team_box_{}.parquet", range(2011, 2028)),
    ("ncaam", "espn_mens_college_basketball_schedules", "mbb_schedule_{}.parquet", range(2011, 2028)),
]

def main():
    for sport, tag, pattern, years in SETS:
        for y in years:
            name = pattern.format(y)
            fetch(f"{BASE}/{tag}/{name}", f"{tag}/{name}", sport, SOURCE, LICENSE, pause=0.05)
        print("done", tag)

if __name__ == "__main__":
    main()
