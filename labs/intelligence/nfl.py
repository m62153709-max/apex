"""INT-E01/E02: incremental value of timestamped NFL injury reports over Elo.

uv run python -m labs.intelligence.nfl val    (selection only; test never touched)
uv run python -m labs.intelligence.nfl test   (after preregistration; saves experiments)
"""
import json, sys
import numpy as np
import pandas as pd
from apex import RAW, PROCESSED, metrics as M, experiment
from .common import elo, tune_elo, predict

D = RAW / "nfl" / "intelligence"
STATUS_W = {"Out": 1.0, "Doubtful": 0.85, "Questionable": 0.25, "Probable": 0.05}
TEAM = {"SD": "LAC", "STL": "LA", "OAK": "LV", "SL": "LA", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
SPLIT = {**{s: "train" for s in range(2013, 2019)}, **{s: "val" for s in range(2019, 2022)},
         **{s: "test" for s in range(2022, 2025)}}

def load_games():
    g = pd.read_csv(D / "games.csv")
    g = g[g.season <= 2024].copy()
    g["kickoff"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    g["home"], g["away"] = g.home_team.replace(TEAM), g.away_team.replace(TEAM)
    g["neutral"] = g.location.eq("Neutral")
    g["margin"] = g.result
    return g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)

def snap_history():
    s = pd.concat([pd.read_parquet(D / f"snap_counts_new_{y}.parquet") for y in range(2012, 2025)])
    s["team"] = s.team.replace(TEAM)
    s = s.dropna(subset=["gsis_id"])
    return s[["game_id", "gsis_id", "team", "offense_pct", "defense_pct"]]

def features(g):
    inj = pd.concat([pd.read_parquet(D / f"injuries_{y}.parquet") for y in range(2013, 2025)])
    inj["team"] = inj.team.replace(TEAM)
    inj = inj[inj.report_status.isin(STATUS_W)].copy()
    inj["ts"] = pd.to_datetime(inj.date_modified, utc=True, errors="coerce")
    long = pd.concat([g[["game_id", "season", "week", "kickoff", s]].rename(columns={s: "team"}) for s in ("home", "away")])
    n_rows = len(inj)
    inj = inj.merge(long, on=["season", "week", "team"], how="left")
    audit = {"status_rows": n_rows, "no_game_match": int(inj.game_id.isna().sum()),
             "missing_timestamp": int(inj.ts.isna().sum()),
             "at_or_after_kickoff": int((inj.ts >= inj.kickoff).sum())}
    inj = inj[inj.game_id.notna() & inj.ts.notna() & (inj.ts < inj.kickoff)]
    inj = inj.sort_values("ts").drop_duplicates(["game_id", "gsis_id"], keep="last")
    audit["rows_used"] = len(inj)

    sn = snap_history().merge(g[["game_id", "kickoff"]], on="game_id").sort_values("kickoff")
    by_player = {p: (d.kickoff.dt.tz_localize(None).to_numpy(), d.offense_pct.to_numpy(), d.defense_pct.to_numpy(), d.game_id.to_numpy())
                 for p, d in sn.groupby("gsis_id")}
    team_games = {t: (d.kickoff.dt.tz_localize(None).to_numpy(), d.game_id.to_numpy()) for t, d in long.sort_values("kickoff").groupby("team")}
    rows = []
    for x in inj.itertuples():
        w = STATUS_W[x.report_status]
        rec = {"game_id": x.game_id, "team": x.team, "count_out": float(x.report_status in ("Out", "Doubtful"))}
        for col in ("qb", "off", "def", "qb_fresh", "off_fresh", "def_fresh"):
            rec[col] = 0.0
        h = by_player.get(x.gsis_id)
        if h is not None:
            k = x.kickoff.tz_localize(None).to_datetime64()
            prior = np.flatnonzero((h[0] < k) & (h[0] > k - np.timedelta64(400, "D")))[-4:]
            if len(prior):
                o, d = h[1][prior].mean(), h[2][prior].mean()
                tk, tid = team_games[x.team]
                last = tid[tk < k][-4:]
                played = np.isin(last, h[3]).mean() if len(last) else 0.0  # share of team's last 4 games
                side = "qb" if x.position == "QB" else ("off" if o >= d else "def")
                role = o if side in ("qb", "off") else d
                rec[side], rec[side + "_fresh"] = w * role, w * role * played
        rows.append(rec)
    t = pd.DataFrame(rows).groupby(["game_id", "team"]).sum()
    cols = list(t.columns)
    for side in ("home", "away"):
        v = t.reindex(pd.MultiIndex.from_frame(g[["game_id", side]])).fillna(0.0)
        for c in cols:
            g[f"{side}_{c}"] = v[c].to_numpy()
    for c in cols:
        g[f"d_{c}"] = g[f"home_{c}"] - g[f"away_{c}"]
    return g, audit

def build():
    g = load_games()
    par = tune_elo(g[g.season <= 2018].reset_index(drop=True), g[g.season <= 2018].reset_index(drop=True).season >= 2013,
                   ks=(12, 16, 20, 25, 32), hfas=(35, 48, 60))
    g["elo"] = elo(g, **par) / 100
    g, audit = features(g)
    g["rest"] = (g.home_rest - g.away_rest).clip(-7, 7) / 7
    g = g[g.season.isin(SPLIT) & g.margin.notna()].copy()
    g["split"] = g.season.map(SPLIT)
    g["event_id"], g["event_time"] = g.game_id, g.kickoff
    PROCESSED.mkdir(parents=True, exist_ok=True)
    g.to_parquet(PROCESSED / "intelligence_nfl.parquet", index=False)
    return g.reset_index(drop=True), par, audit

BASE = ["elo", "rest"]
SPECS = {
    "elo": BASE,
    "inj_role": BASE + ["d_qb", "d_off", "d_def"],
    "inj_fresh": BASE + ["d_qb_fresh", "d_off_fresh", "d_def_fresh"],
    "inj_qb_only": BASE + ["d_qb_fresh"],
    "inj_nonqb_only": BASE + ["d_off_fresh", "d_def_fresh"],
    "inj_counts_unweighted": BASE + ["d_count_out"],
}
CANDIDATES = ["inj_role", "inj_fresh"]

def run(stage):
    g, par, audit = build()
    print("elo", par, "audit", audit, g.split.value_counts().to_dict())
    for task, eid in (("binary", "INT-E01"), ("continuous", "INT-E02")):
        specs = dict(SPECS)
        pre = predict(g, specs, task, ["val"])
        pref = "p__" if task == "binary" else "mu__"
        loss = {n: float(np.mean(M.log_loss_each(pre.y, pre[pref + n]) if task == "binary" else
                                 M.crps_gaussian_each(pre.y, pre[pref + n], pre["sigma__" + n]))) for n in specs}
        primary = min(CANDIDATES, key=loss.get)
        print(eid, "val", {k: round(v, 5) for k, v in loss.items()}, "primary", primary)
        if stage != "test":
            continue
        preds = predict(g, specs, task, ["val", "test"])
        if task == "binary":
            ml = g.set_index("event_id")
            def imp(m): return np.where(m < 0, -m / (-m + 100), 100 / (m + 100))
            ph, pa = imp(ml.home_moneyline), imp(ml.away_moneyline)
            mkt = pd.Series(ph / (ph + pa), index=ml.index)
            preds["p__market_close_benchmark"] = preds.event_id.map(mkt).fillna(0.5)
        else:
            preds["mu__market_close_benchmark"] = preds.event_id.map(g.set_index("event_id").spread_line)
            resid = preds[preds.split == "val"]
            preds["sigma__market_close_benchmark"] = float(np.std(resid.y - resid["mu__market_close_benchmark"]))
        n = g.split.value_counts()
        meta = {
            "id": eid, "agent": "intelligence", "sport": "NFL",
            "title": f"Timestamped injury reports over Elo ({'home win' if task == 'binary' else 'home margin'})",
            "hypothesis_ids": ["INT-H01", "INT-H02", "INT-H03", "INT-H04"] if task == "binary" else ["INT-H05"],
            "task": task,
            "dataset": {"sources": ["nflverse injuries", "nflverse snap_counts", "nflverse/nfldata games.csv"],
                        "n_train": int(n["train"]), "n_val": int((preds.split == "val").sum()),
                        "n_test": int((preds.split == "test").sum()), "train_period": "2013-2018",
                        "val_period": "2019-2021", "test_period": "2022-2024", "injury_row_audit": audit},
            "models": {k: {"description": "linear model on " + ", ".join(v), "params": {"elo": par},
                           "complexity": len(v)} for k, v in specs.items()} |
                      {"market_close_benchmark": {"description": "closing line, benchmark only (never a feature)",
                                                  "params": {}, "complexity": 0}},
            "baseline": "elo", "primary": primary,
            "ablations": [{"added": "QB absences", "model": "inj_qb_only", "note": "vs elo"},
                          {"added": "non-QB absences", "model": "inj_nonqb_only", "note": "vs elo"},
                          {"added": "unweighted Out+Doubtful count", "model": "inj_counts_unweighted", "note": "no role weights"},
                          {"removed": "freshness weighting", "model": "inj_role" if primary == "inj_fresh" else "inj_fresh", "note": ""}],
            "status": "Preliminary", "interpretation": "see research/reports/intelligence.md",
            "weaknesses": "date_modified is a last-modified stamp from a retrospective release, not an archived snapshot; "
                          "IR/PUP players are absent from injury reports; no 2025-26 timestamps; fixed status weights; "
                          "Elo baseline has no QB rating, weaker than the market.",
            "next_action": "independent audit; archive live reports prospectively",
            "run_command": "uv run python -m labs.intelligence.nfl test",
        }
        lo = lambda n: (M.log_loss_each(t.y, t[pref + n]) if task == "binary" else
                        M.crps_gaussian_each(t.y, t[pref + n], t["sigma__" + n]))
        t = preds[preds.split == "test"]
        day = pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d")
        bs = M.paired_bootstrap(lo(primary) - lo("elo"), day)
        meta["status"] = "Preliminary" if bs["ci95"][1] < 0 else ("Rejected" if bs["mean"] >= 0 else "Inconclusive")
        experiment.save(meta, preds)
        print(eid, "saved", meta["status"])

if __name__ == "__main__":
    run(sys.argv[1])
