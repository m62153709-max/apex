"""INT-E10 (pending) step 0: sample-size inventory of the prospective pregame archive. Counts only, no outcome or
forecast metric is computed here. Output: data/processed/intelligence_p3/archive_inventory.json
uv run python -m labs.intelligence.phase3.archive_inventory"""
import json
import pandas as pd
from apex import PROCESSED

SRC, OUT = PROCESSED / "pregame", PROCESSED / "intelligence_p3"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inj = pd.read_json(SRC / "injuries.jsonl", lines=True)
    st = pd.read_json(SRC / "starters.jsonl", lines=True)
    inj["retrieved_at"] = pd.to_datetime(inj.retrieved_at, utc=True)
    r = {"snapshots": sorted(inj.snapshot.unique().tolist()),
         "first_retrieved": str(inj.retrieved_at.min()), "last_retrieved": str(inj.retrieved_at.max())}
    nba = inj[inj.source.str.startswith("NBA official") & inj.event.notna() & ~inj.status.isin(["NOT YET SUBMITTED"])]
    key = ["event", "team", "player"]
    nba = nba.sort_values("retrieved_at")
    g = nba.groupby(key).status.agg(["first", "last", "nunique", "size"])
    r["nba_official_player_events"] = int(len(g))
    r["nba_events"] = int(nba.event.nunique())
    r["nba_player_events_with_status_change"] = int((g["nunique"] > 1).sum())
    r["nba_player_events_questionable_or_doubtful_any_time"] = int(
        nba[nba.status.isin(["Questionable", "Doubtful"])].groupby(key).ngroups)
    nl = st[st.source.str.startswith("NBA") & st.status.eq("Expected")]
    r["nba_lineup_statuses"] = st[st.source.str.startswith("NBA")].status.value_counts().to_dict()
    r["nba_lineup_team_games_expected"] = int(nl.groupby(["event", "team"]).ngroups) if len(nl) else 0
    r["nba_lineup_confirmed_rows"] = int((st.status == "Confirmed").sum())
    nfl = inj[inj.source.str.startswith("nflverse")]
    r["nfl_official_player_rows"] = int(len(nfl)); r["nfl_events"] = int(nfl.event.nunique())
    r["hours_before_tip_covered"] = None
    nba2 = nba.assign(es=pd.to_datetime(nba.event_start, utc=True))
    h = (nba2.es - nba2.retrieved_at).dt.total_seconds() / 3600
    r["hours_before_tip_range"] = [round(float(h.min()), 2), round(float(h.max()), 2)] if len(h) else None
    r["outcomes_available_in_lab_data"] = "none scored here: ESPN boxscore raw files must be refreshed after games"
    (OUT / "archive_inventory.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps(r, indent=1, default=str))


if __name__ == "__main__":
    main()
