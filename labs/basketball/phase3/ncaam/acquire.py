"""BB NCAAM phase 3 data: player box scores 2011-2027 (roster continuity) and pre-2011 team box + schedules
(untouched holdout seasons). Same source/licence as Phase I; fetched through apex.data.fetch (cached, provenance)."""
from apex.data import fetch

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SRC = "sportsdataverse-data releases (ESPN-derived box scores/schedules)"
LIC = "CC-BY-4.0 (sportsdataverse-data repository licence); underlying facts from ESPN"
SETS = [("espn_mens_college_basketball_player_boxscores", "player_box_{}.parquet", range(2011, 2028)),
        ("espn_mens_college_basketball_team_boxscores", "team_box_{}.parquet", range(2003, 2011)),
        ("espn_mens_college_basketball_schedules", "mbb_schedule_{}.parquet", range(2003, 2011))]

def main():
    for tag, pat, years in SETS:
        for y in years:
            n = pat.format(y)
            fetch(f"{BASE}/{tag}/{n}", f"{tag}/{n}", "ncaam", SRC, LIC, pause=0.5)
        print("done", tag)

if __name__ == "__main__":
    main()
