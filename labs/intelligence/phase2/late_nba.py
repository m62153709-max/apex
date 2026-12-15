"""INT-E06/E07: do late NBA injury-report changes add value beyond the earlier report?

uv run python -m labs.intelligence.phase2.late_nba
"""
import pandas as pd

from apex.data import fetch

from .. import nba
from ..common import elo, tune_elo, predict
from ..data import SDV, SDV_LIC
from .common import compare, save

SPLIT = {**nba.SPLIT, 2027: "test"}
FEATS = ["d_min_fresh", "d_pts_fresh", "d_min_all"]
CHG = ["chg_min_fresh", "chg_pts_fresh", "chg_min_all"]


def read(tag, name):
    """Cached Phase I files; 2026-27 schedule/log files are fetched if absent."""
    p = nba.D / f"{tag}__{name}.parquet"
    if not p.exists():
        p = fetch(f"{SDV}/{tag}/{name}.parquet", f"intelligence/{tag}__{name}.parquet", "nba", "sportsdataverse", SDV_LIC)
    return pd.read_parquet(p)


def patched_loaders():
    """Phase I loaders stop at season 2026; rebuild them through 2027 without editing the audited module."""
    cache = {}

    def concat(tag, stem, years):
        if (tag, stem) not in cache:
            cache[tag, stem] = pd.concat([read(tag, f"{stem}_{y}") for y in years])
        return cache[tag, stem]

    def load_games():
        s = concat("nba_stats_schedules", "nba_schedule", range(2018, 2028))
        s = s[s.season_type.isin(["regular-season", "playoffs", "play-in", "nba-cup"])].dropna(subset=["home_pts", "away_pts"])
        s = s[(s.home_pts > 0) & (s.away_pts > 0)].drop_duplicates("game_id").copy()
        s["date"] = pd.to_datetime(s.game_date).dt.strftime("%Y-%m-%d")
        s["home"], s["away"] = s.home_team_abbreviation, s.away_team_abbreviation
        e = concat("espn_nba_schedules", "nba_schedule", range(2019, 2028)).copy()
        e["tip"] = pd.to_datetime(e.date, utc=True, format="ISO8601")
        e = e[e.time_valid.astype(bool)].copy()
        e["date"] = e.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        e["home"] = e.home_abbreviation.replace(nba.ESPN)
        e["neutral"] = e.neutral_site.fillna(False).astype(bool)
        g = s.merge(e[["date", "home", "tip", "neutral"]].drop_duplicates(["date", "home"]), on=["date", "home"], how="left")
        g["neutral"] = g.neutral.eq(True)
        g["margin"] = g.home_pts - g.away_pts
        g["season"] = g.season.astype(int)
        g["order"] = pd.to_datetime(g.date)
        return g.sort_values(["order", "game_id"]).reset_index(drop=True)

    def player_logs():
        p = concat("nba_stats_player_game_logs", "player_game_logs", range(2018, 2028))
        p = p.drop_duplicates(["player_id", "game_id"]).copy()
        p["d"] = pd.to_datetime(p.game_date)
        p["min"] = pd.to_numeric(p["min"], errors="coerce").fillna(0)
        return p.sort_values(["d", "game_id"])

    def snapshots(g):
        r = concat("nba_stats_injury_report", "injury_report", range(2019, 2028))
        r = r[r.game_id.notna() & r.report_datetime.notna()].copy()
        r["ts"] = (pd.to_datetime(r.report_datetime)
                   .dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward").dt.tz_convert("UTC"))
        r = r.merge(g.loc[g.tip.notna(), ["game_id", "tip"]], on="game_id")
        audit = {"report_rows": len(r), "rows_after_cutoff_excluded": int((r.ts > r.tip - nba.CUTOFF).sum())}
        r = r[(r.ts <= r.tip - nba.CUTOFF) & (r.ts >= r.tip - pd.Timedelta(days=3))]
        r = r[r.ts == r.groupby(["game_id", "team_id"]).ts.transform("max")]
        r["team_id"] = r.team_id.astype("int64")
        r["not_submitted"] = r.reason.fillna("").str.contains("NOT YET SUBMITTED", case=False)
        return r, audit

    nba.load_games, nba.player_logs, nba.snapshots = load_games, player_logs, snapshots


def at_cutoff(base, hours):
    nba.CUTOFF = pd.Timedelta(hours=hours)
    g, audit = nba.features(base.copy())
    return g.set_index("game_id"), audit


def build(early_hours):
    g = nba.load_games()
    tr = g[g.season <= 2022].reset_index(drop=True)
    par = tune_elo(tr, tr.season >= 2019, ks=(4, 6, 8, 12, 16, 20), hfas=(40, 60, 80, 100))
    g["elo"] = elo(g, **par) / 100
    g = nba.rest_flags(g)
    g = g[g.season.isin(SPLIT)].reset_index(drop=True)
    late, _ = at_cutoff(g, 0.5)
    early, _ = at_cutoff(g, early_hours)
    nba.CUTOFF = pd.Timedelta(minutes=30)
    d = early.copy()
    for c, f in zip(CHG, FEATS):
        d[c] = late[f] - early[f]
        d["late_" + f] = late[f]
    d["late_ok"] = late.home_reported & late.away_reported
    n = len(d)
    d = d[d.tip.notna() & d.home_reported & d.away_reported & d.late_ok].reset_index()
    d["split"] = d.season.map(SPLIT)
    d["event_id"], d["event_time"] = d.game_id, d.tip
    cover = {"games": n, "with_reports_at_both_cutoffs": len(d), "by_season": d.season.value_counts().sort_index().to_dict(),
             "share_with_any_change": round(float((d[CHG].abs().sum(axis=1) > 1e-9).mean()), 3)}
    return d, par, {str(k): v for k, v in cover.items()}


SPECS = {"elo": ["elo", "b2b"], "early_report": ["elo", "b2b", *FEATS],
         "early_plus_changes": ["elo", "b2b", *FEATS, *CHG],
         "late_report": ["elo", "b2b", *("late_" + f for f in FEATS)]}


def main():
    patched_loaders()
    built = {h: build(h) for h in (6, 24)}
    for task, eid, mine in (("binary", "INT-E06", -0.002), ("continuous", "INT-E07", -0.03)):
        g, par, cover = built[6]
        preds = predict(g, SPECS, task, ["val", "test"])
        season = dict(zip(g.event_id, g.season))
        t = preds[preds.split == "test"]
        secondary = {"test_2026_27_only": compare(t[t.event_id.map(season) == 2027], "early_plus_changes",
                                                  "early_report", task),
                     "late_vs_early": compare(t, "late_report", "early_report", task)}
        g24 = built[24][0]
        p24 = predict(g24, SPECS, task, ["val", "test"])
        secondary["early_24h_changes"] = compare(p24[p24.split == "test"], "early_plus_changes", "early_report", task)
        for s in sorted(t.event_id.map(season).unique()):
            secondary[f"season_{s}"] = compare(t[t.event_id.map(season) == s], "early_plus_changes", "early_report", task)
        preds["group__season"] = preds.event_id.map(season)
        meta = {
            "id": eid, "sport": "NBA",
            "title": "Late injury-report changes beyond the report 6h before tip (" +
                     ("home win)" if task == "binary" else "home margin)"),
            "hypothesis_ids": ["INT-H13"], "task": task,
            "dataset": {"sources": ["sportsdataverse nba_stats_injury_report", "nba_stats_schedules",
                                    "nba_stats_player_game_logs", "espn_nba_schedules"],
                        "n_train": int((g.split == "train").sum()), "n_val": int((preds.split == "val").sum()),
                        "n_test": int((preds.split == "test").sum()), "train_period": "2018-19 to 2021-22",
                        "val_period": "2022-23 to 2023-24", "test_period": "2024-25 to 2026-27 (to 2026-12-13)",
                        "coverage": cover, "secondary": secondary},
            "models": {k: {"description": "linear model on " + ", ".join(v), "params": {"elo": par},
                           "complexity": len(v)} for k, v in SPECS.items()},
            "baseline": "early_report", "primary": "early_plus_changes",
            "ablations": [{"removed": "all injury information", "model": "elo", "note": "vs early report"},
                          {"added": "late report replaces early", "model": "late_report", "note": ""}],
            "weaknesses": "retrospective report archive (stamps are slot labels, not proof of visibility); 2024-25 and "
                          "2025-26 seen in Phase I; 2026-27 alone is small; fixed status weights; Elo baseline has no "
                          "roster ratings; gameday starting lineups not used; no market benchmark.",
            "next_action": "independent audit; repeat on the prospective archive, which stores true retrieval times",
            "run_command": "uv run python -m labs.intelligence.phase2.late_nba",
        }
        save(meta, preds, mine)
        print(cover, secondary)


if __name__ == "__main__":
    main()
