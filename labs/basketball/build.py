"""Build and validate processed game/player tables. Writes data/processed/basketball/*.parquet and
validation.json (every issue found, with counts). Re-runnable; reads only cached raw files (+ ESPN scoreboard
snapshots fetched by refresh.py if present)."""
import json
import numpy as np
import pandas as pd
from apex import RAW, PROCESSED

OUT = PROCESSED / "basketball"
NBA_IDS = set(range(1, 31))


def _read(sport, tag, pattern, years):
    return [(y, pd.read_parquet(RAW / sport / tag / pattern.format(y))) for y in years]


def build_games(sport, years, issues):
    tag_box = "espn_nba_team_boxscores" if sport == "nba" else "espn_mens_college_basketball_team_boxscores"
    tag_s = "espn_nba_schedules" if sport == "nba" else "espn_mens_college_basketball_schedules"
    s_pat = "nba_schedule_{}.parquet" if sport == "nba" else "mbb_schedule_{}.parquet"
    box = pd.concat([d for _, d in _read(sport, tag_box, "team_box_{}.parquet", years)], ignore_index=True)
    sched = []
    for _, d in _read(sport, tag_s, s_pat, years):
        keep = [c for c in ["game_id", "season", "season_type", "date", "neutral_site", "venue_full_name",
                            "venue_address_city", "status_type_completed", "status_type_name", "status_period",
                            "home_id", "away_id", "home_score", "away_score", "home_conference_id",
                            "away_conference_id", "conference_competition", "home_display_name",
                            "away_display_name", "home_abbreviation", "away_abbreviation",
                            "home_location", "away_location", "time_valid", "notes_headline"] if c in d]
        sched.append(d[keep])
    sched = pd.concat(sched, ignore_index=True)
    iss = issues.setdefault(sport, {})
    iss["box_rows_raw"] = len(box)
    iss["schedule_rows_raw"] = len(sched)
    iss["schedule_duplicate_game_id"] = int(sched.game_id.duplicated().sum())
    sched = sched.drop_duplicates("game_id", keep="last")
    iss["box_duplicate_game_team"] = int(box.duplicated(["game_id", "team_id"]).sum())
    box = box.drop_duplicates(["game_id", "team_id"], keep="last")
    for c in ["game_id", "team_id"]:
        box[c] = box[c].astype("int64")
    sched["game_id"] = sched.game_id.astype("int64")
    for c in ["home_id", "away_id", "home_score", "away_score"]:
        sched[c] = pd.to_numeric(sched[c], errors="coerce")
    if sport == "nba":
        ok = sched.home_id.isin(NBA_IDS) & sched.away_id.isin(NBA_IDS) & sched.season_type.isin([2, 3, 5])
        iss["schedule_non_franchise_or_preseason_excluded"] = int((~ok).sum())
        sched = sched[ok]
    n_per = box.groupby("game_id").size()
    iss["games_without_exactly_two_box_rows"] = int((n_per != 2).sum())

    num = ["team_score", "opponent_team_score", "field_goals_made", "field_goals_attempted",
           "three_point_field_goals_made", "three_point_field_goals_attempted", "free_throws_made",
           "free_throws_attempted", "offensive_rebounds", "turnovers", "total_turnovers"]
    for c in num:
        box[c] = pd.to_numeric(box[c], errors="coerce")
    tov = box.total_turnovers.where(box.total_turnovers > 0, box.turnovers)
    box["tov"] = tov
    pts = 2 * box.field_goals_made + box.three_point_field_goals_made + box.free_throws_made
    iss["box_points_from_shooting_ne_score"] = int((pts != box.team_score).sum())
    cols = ["game_id", "team_id", "team_score", "field_goals_made", "field_goals_attempted",
            "three_point_field_goals_made", "three_point_field_goals_attempted", "free_throws_made",
            "free_throws_attempted", "offensive_rebounds", "tov"]
    b = box[cols].rename(columns={"field_goals_made": "fgm", "field_goals_attempted": "fga",
                                  "three_point_field_goals_made": "fg3m", "three_point_field_goals_attempted": "fg3a",
                                  "free_throws_made": "ftm", "free_throws_attempted": "fta",
                                  "offensive_rebounds": "orb", "team_score": "score"})
    g = sched.merge(b.rename(columns={c: "h_" + c for c in b.columns if c != "game_id"}).rename(columns={"h_team_id": "home_id"}),
                    on=["game_id", "home_id"], how="left")
    g = g.merge(b.rename(columns={c: "a_" + c for c in b.columns if c != "game_id"}).rename(columns={"a_team_id": "away_id"}),
                on=["game_id", "away_id"], how="left")
    done = g.status_type_completed.fillna(False).astype(bool)
    iss["completed_games_missing_box"] = int((done & (g.h_score.isna() | g.a_score.isna())).sum())
    mism = done & g.h_score.notna() & g.a_score.notna() & ((g.h_score != g.home_score) | (g.a_score != g.away_score))
    iss["schedule_vs_box_score_mismatch"] = int(mism.sum())
    # box score is authoritative when present; schedule score is used only if box rows are absent
    g["home_score"] = g.h_score.fillna(g.home_score)
    g["away_score"] = g.a_score.fillna(g.away_score)
    g["tip"] = pd.to_datetime(g.date, utc=True)
    g["date_et"] = g.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    bad = done & ((g.home_score == g.away_score) | (g.home_score <= 0) | (g.away_score <= 0))
    iss["completed_tied_or_zero_score_dropped"] = int(bad.sum())
    g = g[~bad].copy()
    done = g.status_type_completed.fillna(False).astype(bool)
    # possessions estimate (mean of both teams)
    for p in ("h_", "a_"):
        g[p + "poss"] = g[p + "fga"] + 0.44 * g[p + "fta"] - g[p + "orb"] + g[p + "tov"]
    g["poss"] = (g.h_poss + g.a_poss) / 2
    lo, hi = (65, 140) if sport == "nba" else (45, 115)
    implaus = g.poss.notna() & ~g.poss.between(lo, hi)
    iss["implausible_possessions_set_missing"] = int(implaus.sum())
    g.loc[implaus, "poss"] = np.nan
    g["completed"] = done
    g["neutral"] = g.neutral_site.fillna(False).astype(bool)
    g["periods"] = pd.to_numeric(g.status_period, errors="coerce")
    g = g.sort_values(["tip", "game_id"]).reset_index(drop=True)
    d = g[g.completed]
    iss["completed_games_used"] = int(len(d))
    dup = d.duplicated(["date_et", "home_id", "away_id"])
    iss["same_day_same_matchup_duplicates_dropped"] = int(dup.sum())
    g = g.drop(index=d[dup].index).reset_index(drop=True)
    iss["completed_by_season"] = {int(k): int(v) for k, v in g[g.completed].groupby("season").size().items()}
    if sport == "nba":
        reg = g[g.completed & (g.season_type == 2)]
        tg = pd.concat([reg[["season", "home_id"]].rename(columns={"home_id": "t"}),
                        reg[["season", "away_id"]].rename(columns={"away_id": "t"})]).groupby(["season", "t"]).size()
        iss["regular_season_games_per_team_min_max"] = {int(s): [int(x.min()), int(x.max())] for s, x in tg.groupby("season")}
    return g


def build_players(games, issues):
    years = range(2004, 2028)
    frames = [d for _, d in _read("nba", "espn_nba_player_boxscores", "player_box_{}.parquet", years)]
    p = pd.concat(frames, ignore_index=True)
    iss = issues["nba"]
    iss["player_rows_raw"] = len(p)
    p["game_id"] = p.game_id.astype("int64")
    p = p[p.game_id.isin(set(games.game_id))]
    p = p[p.athlete_id.notna()].copy()
    iss["player_duplicate_game_athlete"] = int(p.duplicated(["game_id", "athlete_id"]).sum())
    p = p.drop_duplicates(["game_id", "athlete_id"])
    num = ["minutes", "points", "rebounds", "assists", "steals", "blocks", "turnovers", "fouls",
           "field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted",
           "offensive_rebounds", "defensive_rebounds", "three_point_field_goals_made"]
    for c in num:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["minutes"] = p.minutes.fillna(0)
    p[num[1:]] = p[num[1:]].fillna(0)
    p["athlete_id"] = p.athlete_id.astype("int64")
    p["team_id"] = p.team_id.astype("int64")
    p["starter"] = p.starter.fillna(False).astype(bool)
    keep = ["game_id", "athlete_id", "athlete_display_name", "team_id", "starter"] + num
    p = p[keep].merge(games[["game_id", "season", "season_type", "tip", "date_et", "home_id", "away_id",
                             "home_score", "away_score"]], on="game_id")
    agg = p.groupby(["game_id", "team_id"]).agg(pts=("points", "sum"), mins=("minutes", "sum")).reset_index()
    m = agg.merge(games[["game_id", "home_id", "home_score", "away_score"]], on="game_id")
    team_score = np.where(m.team_id == m.home_id, m.home_score, m.away_score)
    iss["team_games_player_points_ne_team_score"] = int((m.pts != team_score).sum())
    iss["team_games_minutes_outside_230_320"] = int((~m.mins.between(230, 320)).sum())
    games_with = set(agg.game_id)
    iss["completed_games_without_player_box"] = int((games.completed & ~games.game_id.isin(games_with)).sum())
    return p.sort_values(["tip", "game_id", "athlete_id"]).reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    issues = {}
    nba = build_games("nba", range(2004, 2028), issues)
    mbb = build_games("ncaam", range(2011, 2028), issues)
    try:
        from labs.basketball.refresh import apply_refresh
        nba = apply_refresh(nba, "nba", issues)
        mbb = apply_refresh(mbb, "ncaam", issues)
    except ImportError:
        pass
    players = build_players(nba, issues)
    nba.to_parquet(OUT / "nba_games.parquet", index=False)
    mbb.to_parquet(OUT / "ncaam_games.parquet", index=False)
    players.to_parquet(OUT / "nba_players.parquet", index=False)
    (OUT / "validation.json").write_text(json.dumps(issues, indent=1))
    print(json.dumps(issues, indent=1))


if __name__ == "__main__":
    main()
