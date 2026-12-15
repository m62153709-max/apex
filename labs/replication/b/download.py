"""Fetch the extra public files used by replication agent B (cached; provenance via apex.data.fetch).
Note: tennis-data.co.uk answered 403 to this client on 2026-12-14, so it is not used (not circumvented).
run: uv run python -m labs.replication.b.download
"""
from apex.data import fetch

RS = ("Retrosheet free use; required notice: 'The information used here was obtained free of charge from and is "
      "copyrighted by Retrosheet. Interested parties may contact Retrosheet at 20 Sunset Rd., Newark, DE 19711.'")
FD = "football-data.co.uk free download; no explicit licence, research use only"


def main():
    for y in [2005, 2011, 2012, 2013, 2014]:
        fetch(f"https://www.retrosheet.org/downloads/{y}/{y}csvs.zip", f"retrosheet/{y}csvs.zip", "mlb",
              "Retrosheet season CSVs", RS)
    for y in range(2004, 2026):
        fetch(f"https://www.retrosheet.org/gamelogs/gl{y}.zip", f"retrosheet_gl/gl{y}.zip", "mlb",
              "Retrosheet game logs", RS)
    for a in range(9, 26):
        s = f"{a:02d}{a+1:02d}"
        fetch(f"https://www.football-data.co.uk/mmz4281/{s}/E0.csv", f"footballdata/E0_{s}.csv", "soccer",
              "football-data.co.uk Premier League", FD, pause=1.0)
    # English leagues for the Wheatcroft experiment (E0 before 2009/10 plus four lower divisions)
    for a in range(5, 26):
        s = f"{a:02d}{a+1:02d}"
        for div in ["E0", "E1", "E2", "E3", "EC"]:
            if div == "E0" and a >= 9:
                continue
            fetch(f"https://www.football-data.co.uk/mmz4281/{s}/{div}.csv", f"footballdata/{div}_{s}.csv",
                  "soccer", "football-data.co.uk English leagues", FD, pause=0.5)


if __name__ == "__main__":
    main()
