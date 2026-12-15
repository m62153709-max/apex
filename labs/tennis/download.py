"""Download all tennis inputs through apex.data.fetch (provenance + licence recorded).

Run: uv run python -m labs.tennis.download
"""
from apex.data import fetch

MIRROR = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main"
TML = "https://raw.githubusercontent.com/Tennismylife/TML-Database/master"
MCP = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master"
FORK = "https://raw.githubusercontent.com/ppaulojr/tennis_wta/master"
CC = "CC BY-NC-SA 4.0 (attribution Jeff Sackmann / Tennis Abstract; non-commercial)"
TML_LIC = ("TennisMyLife public terms: personal, educational, non-commercial research use only; "
           "no commercial use or raw redistribution")
YEARS = range(2000, 2027)
# Direct static CSV links published on the TennisMyLife database page (robots.txt allows /data/).
TMLW = "https://stats.tennismylife.org/data"


def main():
    for tour in ("atp", "wta"):
        for y in YEARS:
            fetch(f"{MIRROR}/{tour}/{tour}_matches_{y}.csv", f"mirror/{tour}_matches_{y}.csv", "tennis",
                  f"Aneeshers/tennis-sackmann-archive mirror of Sackmann tennis_{tour}", CC)
    for f in ("README.md", "LICENSE"):
        fetch(f"{MIRROR}/{f}", f"mirror/{f}", "tennis", "Aneeshers/tennis-sackmann-archive", CC)
    for y in YEARS:
        fetch(f"{TMLW}/{y}.csv", f"tmlweb/atp_{y}.csv", "tennis", "stats.tennismylife.org (ATP)", TML_LIC)
        fetch(f"{TMLW}/{y}_wta.csv", f"tmlweb/wta_{y}.csv", "tennis", "stats.tennismylife.org (WTA)", TML_LIC)
    for f in ("ongoing_tourneys", "wta_ongoing_tourneys"):
        fetch(f"{TMLW}/{f}.csv", f"tmlweb/{f}.csv", "tennis", "stats.tennismylife.org", TML_LIC)
    fetch(f"{TML}/README.md", "tml/README.md", "tennis", "Tennismylife/TML-Database", TML_LIC)
    for y in (2005, 2010, 2014):  # independent 2015-era fork of upstream, for integrity checking
        fetch(f"{FORK}/wta_matches_{y}.csv", f"fork2015/wta_matches_{y}.csv", "tennis",
              "ppaulojr/tennis_wta (2015 fork of Sackmann tennis_wta)", CC)
    for g in ("m", "w"):
        fetch(f"{MCP}/charting-{g}-matches.csv", f"mcp/charting-{g}-matches.csv", "tennis",
              "JeffSackmann/tennis_MatchChartingProject", CC)
        for p in ("to-2009", "2010s", "2020s"):
            fetch(f"{MCP}/charting-{g}-points-{p}.csv", f"mcp/charting-{g}-points-{p}.csv", "tennis",
                  "JeffSackmann/tennis_MatchChartingProject", CC)


if __name__ == "__main__":
    main()
