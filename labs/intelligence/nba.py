"""INT-E03/E04: incremental value of timestamped official NBA injury reports over Elo.

uv run python -m labs.intelligence.nba val | test
"""
import sys
import numpy as np
import pandas as pd
from apex import RAW, PROCESSED, metrics as M, experiment
from .common import elo, tune_elo, predict

D = RAW / "nba" / "intelligence"
STATUS_W = {"Out": 1.0, "Doubtful": 0.9, "Questionable": 0.45, "Probable": 0.1, "Available": 0.0}
ESPN = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
SPLIT = {**{s: "train" for s in range(2019, 2023)}, 2023: "val", 2024: "val", 2025: "test", 2026: "test"}
CUTOFF = pd.Timedelta(minutes=30)

def read(tag, name):
    return pd.read_parquet(D / f"{tag}__{name}.parquet")

def load_games():
    s = pd.concat([read("nba_stats_schedules", f"nba_schedule_{y}") for y in range(2018, 2027)])
    s = s[s.season_type.isin(["regular-season", "playoffs", "play-in", "nba-cup"])].dropna(subset=["home_pts", "away_pts"])
    s = s[(s.home_pts > 0) & (s.away_pts > 0)].drop_duplicates("game_id").copy()
    s["date"] = pd.to_datetime(s.game_date).dt.strftime("%Y-%m-%d")
    s["home"], s["away"] = s.home_team_abbreviation, s.away_team_abbreviation
    e = pd.concat([read("espn_nba_schedules", f"nba_schedule_{y}") for y in range(2019, 2027)])
    e["tip"] = pd.to_datetime(e.date, utc=True, format="ISO8601")
    e = e[e.time_valid.astype(bool)].copy()
    e["date"] = e.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    e["home"] = e.home_abbreviation.replace(ESPN)
    e["neutral"] = e.neutral_site.fillna(False).astype(bool)
    g = s.merge(e[["date", "home", "tip", "neutral"]].drop_duplicates(["date", "home"]), on=["date", "home"], how="left")
    g["neutral"] = g.neutral.eq(True)
    g["margin"] = g.home_pts - g.away_pts
    g["season"] = g.season.astype(int)
    g["order"] = pd.to_datetime(g.date)
    return g.sort_values(["order", "game_id"]).reset_index(drop=True)

def player_logs():
    p = pd.concat([read("nba_stats_player_game_logs", f"player_game_logs_{y}") for y in range(2018, 2027)])
    p = p.drop_duplicates(["player_id", "game_id"])
    p["d"] = pd.to_datetime(p.game_date)
    p["min"] = pd.to_numeric(p["min"], errors="coerce").fillna(0)
    return p.sort_values(["d", "game_id"])

def snapshots(g):
    """For each game and team: rows of the last report published at least CUTOFF before tip."""
    r = pd.concat([read("nba_stats_injury_report", f"injury_report_{y}") for y in range(2019, 2027)])
    r = r[r.game_id.notna() & r.report_datetime.notna()].copy()
    r["ts"] = (pd.to_datetime(r.report_datetime)
               .dt.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward").dt.tz_convert("UTC"))
    r = r.merge(g.loc[g.tip.notna(), ["game_id", "tip"]], on="game_id")
    audit = {"report_rows": len(r), "rows_after_cutoff_excluded": int((r.ts > r.tip - CUTOFF).sum())}
    r = r[(r.ts <= r.tip - CUTOFF) & (r.ts >= r.tip - pd.Timedelta(days=3))]
    r = r[r.ts == r.groupby(["game_id", "team_id"]).ts.transform("max")]
    r["team_id"] = r.team_id.astype("int64")
    r["not_submitted"] = r.reason.fillna("").str.contains("NOT YET SUBMITTED", case=False)
    return r, audit

def features(g):
    r, audit = snapshots(g)
    p = player_logs()
    hist = {int(i): (d.d.to_numpy(), d["min"].to_numpy(float), d.pts.to_numpy(float), d.game_id.to_numpy())
            for i, d in p.groupby("player_id")}
    tg = p[["team_id", "game_id", "d"]].drop_duplicates(["team_id", "game_id"])
    team_games = {int(t): (d.d.to_numpy(), d.game_id.to_numpy()) for t, d in tg.groupby("team_id")}
    day = dict(zip(g.game_id, g.order.to_numpy()))
    cols = ("min_all", "min_fresh", "pts_fresh", "count_out")
    rows = []
    listed = r[r.current_status.isin(STATUS_W) & r.person_id.notna()].drop_duplicates(["game_id", "team_id", "person_id"])
    audit["listed_player_rows"] = int(r.current_status.isin(STATUS_W).sum())
    audit["listed_rows_without_player_id"] = int((r.current_status.isin(STATUS_W) & r.person_id.isna()).sum())
    for x in listed.itertuples():
        w = STATUS_W[x.current_status]
        rec = {"game_id": x.game_id, "team_id": x.team_id, **dict.fromkeys(cols, 0.0),
               "count_out": float(x.current_status in ("Out", "Doubtful"))}
        h = hist.get(int(x.person_id))
        if h is not None:
            k = day[x.game_id]
            prior = np.flatnonzero((h[0] < k) & (h[0] > k - np.timedelta64(400, "D")))[-10:]
            if len(prior):
                td, tid = team_games[x.team_id]
                last = tid[td < k][-10:]
                played = np.isin(last, h[3]).mean() if len(last) else 0.0
                mins, pts = h[1][prior].mean(), h[2][prior].mean()
                rec.update(min_all=w * mins / 48, min_fresh=w * mins * played / 48, pts_fresh=w * pts * played / 10)
        rows.append(rec)
    t = pd.DataFrame(rows).groupby(["game_id", "team_id"]).sum()
    rep = r.groupby(["game_id", "team_id"]).not_submitted.all()
    for side in ("home", "away"):
        idx = pd.MultiIndex.from_arrays([g.game_id, g[f"{side}_team_id"].astype("int64")])
        v = t.reindex(idx).fillna(0.0)
        for c in cols:
            g[f"{side}_{c}"] = v[c].to_numpy()
        g[f"{side}_reported"] = rep.reindex(idx).eq(False).to_numpy()
    for c in cols:
        g[f"d_{c}"] = g[f"home_{c}"] - g[f"away_{c}"]
    return g, audit

def rest_flags(g):
    last, b2b = {}, {"home": [], "away": []}
    for x in g.itertuples():
        for side in ("home", "away"):
            t = getattr(x, side)
            b2b[side].append(float(t in last and (x.order - last[t]).days == 1))
            last[t] = x.order
    g["b2b"] = np.array(b2b["home"]) - np.array(b2b["away"])
    return g

def build():
    g = load_games()
    tr = g[g.season <= 2022].reset_index(drop=True)
    par = tune_elo(tr, tr.season >= 2019, ks=(4, 6, 8, 12, 16, 20), hfas=(40, 60, 80, 100))
    g["elo"] = elo(g, **par) / 100
    g = rest_flags(g)
    g, audit = features(g)
    g = g[g.season.isin(SPLIT)].copy()
    audit["games"] = len(g)
    audit["no_tip_time"] = int(g.tip.isna().sum())
    g = g[g.tip.notna() & g.home_reported & g.away_reported].copy()
    audit["games_with_both_reports"] = len(g)
    g["split"] = g.season.map(SPLIT)
    g["event_id"], g["event_time"] = g.game_id, g.tip
    PROCESSED.mkdir(parents=True, exist_ok=True)
    g.drop(columns=["order"]).to_parquet(PROCESSED / "intelligence_nba.parquet", index=False)
    return g.reset_index(drop=True), par, audit

BASE = ["elo", "b2b"]
SPECS = {
    "elo": BASE,
    "inj_minutes_all": BASE + ["d_min_all"],
    "inj_minutes_fresh": BASE + ["d_min_fresh"],
    "inj_fresh_plus_points": BASE + ["d_min_fresh", "d_pts_fresh", "d_min_all"],
    "inj_counts_unweighted": BASE + ["d_count_out"],
}
CANDIDATES = ["inj_minutes_all", "inj_minutes_fresh", "inj_fresh_plus_points"]

def run(stage):
    g, par, audit = build()
    print("elo", par, "audit", audit, g.split.value_counts().to_dict())
    for task, eid in (("binary", "INT-E03"), ("continuous", "INT-E04")):
        pref = "p__" if task == "binary" else "mu__"
        def lo(d, n):
            return (M.log_loss_each(d.y, d[pref + n]) if task == "binary" else
                    M.crps_gaussian_each(d.y, d[pref + n], d["sigma__" + n]))
        pre = predict(g, SPECS, task, ["val"])
        loss = {n: float(np.mean(lo(pre, n))) for n in SPECS}
        primary = min(CANDIDATES, key=loss.get)
        print(eid, "val", {k: round(v, 5) for k, v in loss.items()}, "primary", primary)
        if stage != "test":
            continue
        preds = predict(g, SPECS, task, ["val", "test"])
        t = preds[preds.split == "test"]
        bs = M.paired_bootstrap(lo(t, primary) - lo(t, "elo"), pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d"))
        status = "Preliminary" if bs["ci95"][1] < 0 else ("Rejected" if bs["mean"] >= 0 else "Inconclusive")
        meta = {
            "id": eid, "agent": "intelligence", "sport": "NBA",
            "title": f"Timestamped injury reports over Elo ({'home win' if task == 'binary' else 'home margin'})",
            "hypothesis_ids": ["INT-H06", "INT-H07"] if task == "binary" else ["INT-H08"], "task": task,
            "dataset": {"sources": ["sportsdataverse nba_stats_injury_report", "nba_stats_schedules",
                                    "nba_stats_player_game_logs", "espn_nba_schedules (tip times)"],
                        "n_train": int((g.split == "train").sum()), "n_val": int((preds.split == "val").sum()),
                        "n_test": len(t), "train_period": "2018-19 to 2021-22", "val_period": "2022-23 to 2023-24",
                        "test_period": "2024-25 to 2025-26", "injury_row_audit": audit},
            "models": {k: {"description": "linear model on " + ", ".join(v), "params": {"elo": par},
                           "complexity": len(v)} for k, v in SPECS.items()},
            "baseline": "elo", "primary": primary,
            "ablations": [{"added": "all listed expected minutes", "model": "inj_minutes_all", "note": "vs elo"},
                          {"added": "recently-active expected minutes", "model": "inj_minutes_fresh", "note": "vs elo"},
                          {"added": "points and both minute measures", "model": "inj_fresh_plus_points", "note": "vs elo"},
                          {"added": "unweighted Out+Doubtful count", "model": "inj_counts_unweighted", "note": "no role weights"}],
            "status": status, "interpretation": "see research/reports/intelligence.md",
            "weaknesses": "report archive was compiled retrospectively (file dated 2026-10-30 for past seasons); "
                          "report_datetime is the official slot stamp, read as US Eastern; fixed status weights; "
                          "Elo baseline has no roster information; no market benchmark; cutoff 30 min before tip is "
                          "later than many real decision times.",
            "next_action": "independent audit; test earlier cutoffs prospectively",
            "run_command": "uv run python -m labs.intelligence.nba test",
        }
        experiment.save(meta, preds)
        print(eid, "saved", status)

if __name__ == "__main__":
    run(sys.argv[1])
