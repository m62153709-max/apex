"""Downloads for the intelligence lab (all through apex.data.fetch)."""
from apex.data import fetch

NV = "https://github.com/nflverse/nflverse-data/releases/download"
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
NV_LIC = "nflverse-data release (CC-BY 4.0 per nflverse)"
SDV_LIC = "sportsdataverse-data release (repository terms; upstream NBA official injury report PDFs)"

def nfl(tag, name):
    return fetch(f"{NV}/{tag}/{name}", f"intelligence/{name}", "nfl", "nflverse", NV_LIC)

def games():
    return fetch("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
                 "intelligence/games.csv", "nfl", "nflverse/nfldata", "nflverse (CC-BY 4.0)")

def nba(tag, name):
    return fetch(f"{SDV}/{tag}/{name}", f"intelligence/{tag}__{name}", "nba", "sportsdataverse", SDV_LIC)

def main():
    games()
    for y in range(2009, 2027):
        nfl("injuries", f"injuries_{y}.parquet")
    for y in range(2012, 2027):
        nfl("snap_counts", f"snap_counts_new_{y}.parquet")
    nfl("players", "players.parquet")
    for y in range(2018, 2028):
        nba("nba_stats_schedules", f"nba_schedule_{y}.parquet")
        nba("nba_stats_player_game_logs", f"player_game_logs_{y}.parquet")
        if y >= 2019:
            nba("espn_nba_schedules", f"nba_schedule_{y}.parquet")
    for y in range(2019, 2028):
        nba("nba_stats_injury_report", f"injury_report_{y}.parquet")
    nba("espn_nba_injuries", "injuries_2027.parquet")
    nba("espn_nfl_injuries", "injuries_2026.parquet")

if __name__ == "__main__":
    main()
