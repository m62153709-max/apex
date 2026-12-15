"""Audit batch two: checks on the football prospective plugin output (a dry run saved as JSON; never touches the ledger).

  uv run python -m labs.audit.phase2.plugin_check <plugin_out.json>   -> labs/audit/phase2/plugin_check.json
Checks: contract keys, timestamps vs the schedule file, event_id format and uniqueness, ledger key collisions,
probability and quantile sanity, injury-status coverage, QB listing source, game-model internal consistency.
"""
import collections
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from apex import ROOT, ledger

OUT = ROOT / "labs" / "audit" / "phase2" / "plugin_check.json"


def main(path):
    recs = json.loads(open(path).read())
    now = datetime.now(timezone.utc)
    res = {"n": len(recs), "kinds": dict(collections.Counter(r.get("kind") for r in recs))}
    miss = collections.Counter(k for r in recs for k in ledger.REQUIRED + ["kind", "lab"] if k not in r)
    res["missing_required_keys"] = dict(miss)
    res["labs"] = dict(collections.Counter(r.get("lab") for r in recs))
    res["model_versions"] = dict(collections.Counter(r["model_version"] for r in recs))
    res["experiment_ids"] = dict(collections.Counter(r["experiment_id"] for r in recs))
    ids = collections.Counter(r["event_id"] + "|" + r["model_version"] for r in recs)
    res["duplicate_keys"] = [k for k, v in ids.items() if v > 1][:10]
    old = {(r["event_id"], r.get("model_version")) for r in ledger.forecasts()}
    res["collides_with_existing_ledger_key"] = sum((r["event_id"], r["model_version"]) in old for r in recs)
    es = [datetime.fromisoformat(r["event_start"]) for r in recs]
    res["event_start_min_max"] = [min(es).isoformat(), max(es).isoformat()]
    res["hours_to_start_min_max"] = [round(min((e - now).total_seconds() / 3600 for e in es), 1),
                                     round(max((e - now).total_seconds() / 3600 for e in es), 1)]
    res["cutoff_after_now"] = sum(datetime.fromisoformat(r["information_cutoff"]) > now for r in recs)
    res["tz_naive_event_start"] = sum(datetime.fromisoformat(r["event_start"]).tzinfo is None for r in recs)
    games = [r for r in recs if r["kind"] == "game"]
    players = [r for r in recs if r["kind"] == "player"]
    # schedule cross-check from the freshest refreshed schedule
    import glob
    from apex import RAW
    f = sorted(glob.glob(str(RAW / "nfl" / "refresh" / "games_*.csv")))[-1]
    s = pd.read_csv(f)
    res["schedule_file"] = f.split("/")[-1]
    s = s.set_index("game_id")
    bad = []
    for r in games + players:
        gid = r["event_id"].split(":p")[0]
        if gid not in s.index:
            bad.append((r["event_id"], "game_id not in schedule"))
            continue
        x = s.loc[gid]
        t = pd.Timestamp(f"{x.gameday} {x.gametime}", tz="America/New_York").tz_convert("UTC")
        if abs((datetime.fromisoformat(r["event_start"]) - t.to_pydatetime()).total_seconds()) > 1:
            bad.append((r["event_id"], "start mismatch"))
        if not (pd.isna(x.result) or True):
            bad.append((r["event_id"], "already has result"))
        if pd.notna(x.get("home_score")):
            bad.append((r["event_id"], "schedule already has a score"))
    res["schedule_mismatches"] = bad[:20]
    res["n_schedule_mismatches"] = len(bad)
    # games
    g = pd.DataFrame([{"id": r["event_id"], **r["distribution"], **{"alt_" + k: v for k, v in
                                                                   r["factors"]["alternative_p_home"].items()},
                       "start": r["event_start"], "desc": r["description"]} for r in games])
    if len(g):
        res["game_p_home_range"] = [float(g.p_home.min()), float(g.p_home.max())]
        res["game_sign_conflicts_p_home_vs_margin"] = g[(g.p_home - 0.5) * g.margin_mean < 0][
            ["id", "p_home", "margin_mean"]].to_dict("records")
        res["game_margin_mean_range"] = [float(g.margin_mean.min()), float(g.margin_mean.max())]
        res["game_total_range"] = [float(g.total_mean.min()), float(g.total_mean.max())]
        res["game_sd"] = [float(g.margin_sd.iloc[0]), float(g.total_sd.iloc[0])]
        res["game_q_order_ok"] = bool(((g.margin_q05 < g.margin_mean) & (g.margin_mean < g.margin_q95)).all())
        res["game_max_gap_logit_vs_gbm"] = float((g.p_home - g.alt_gbm).abs().max())
        res["game_text_flags"] = collections.Counter(m for r in games for m in r["missing_information"]
                                                      if "QB" in m and "listed" in m)
        res["game_text_flags"] = dict(res["game_text_flags"])
        res["n_games_unique"] = int(g.id.nunique())
        res["game_ids"] = g.id.tolist()
    # players
    if players:
        rows = []
        for r in players:
            d = r["distribution"]
            stats = [k for k in d if k != "p_play"]
            rows.append({"id": r["event_id"], "p_play": d["p_play"], "stats": stats, "status": r["factors"]["report_status"],
                         "pos": r["factors"]["position"], "team": r["factors"]["team"],
                         "pct4": r["factors"]["expected_snap_share_last4"], "start": r["event_start"],
                         "missing": " | ".join(r["missing_information"]), "d": d, "name": r["factors"]["player"]})
        p = pd.DataFrame(rows)
        res["player_unique_event_ids"] = int(p.id.nunique())
        res["player_p_play_range"] = [float(p.p_play.min()), float(p.p_play.max())]
        res["player_status_counts"] = p.status.value_counts().to_dict()
        res["player_p_play_by_status"] = p.groupby("status").p_play.describe()[["count", "mean", "min", "max"]].round(3).to_dict("index")
        res["players_per_day"] = p.start.str[:10].value_counts().sort_index().to_dict()
        res["players_without_report_text"] = int(p.missing.str.contains("injury report \\(p_play").sum())
        res["games_covered_by_players"] = int(p.id.str.split(":p").str[0].nunique())
        res["games_without_player_records"] = sorted(set(g.id) - set(p.id.str.split(":p").str[0])) if len(g) else []
        bad_q, neg, nonmono, meanout = 0, 0, 0, 0
        for r in players:
            for k, v in r["distribution"].items():
                if k == "p_play":
                    continue
                qs = [v[x] for x in ("q05", "q10", "q25", "q50", "q75", "q90", "q95")]
                if any(np.diff(qs) < -1e-9):
                    nonmono += 1
                if min(qs) < 0:
                    neg += 1
                if not (qs[0] - 1e-6 <= v["mean"] <= qs[-1] + 1e-6):
                    meanout += 1
        res["player_quantile_nonmonotone"], res["player_negative_quantile"], res["player_mean_outside_q05_q95"] = nonmono, neg, meanout
        res["player_stat_counts"] = dict(collections.Counter(k for r in players for k in r["distribution"] if k != "p_play"))
        res["player_pos_counts"] = p.pos.value_counts().to_dict()
        res["qb_records"] = p[p.pos == "QB"][["id", "name", "team", "status", "p_play"]].to_dict("records")
        res["listed_out_or_doubtful"] = p[p.status.isin(["Out", "Doubtful"])][["id", "name", "status", "p_play"]].to_dict("records")[:30]
        res["questionable"] = int((p.status == "Questionable").sum())
        res["high_p_play_but_out"] = int(((p.status == "Out") & (p.p_play > 0.3)).sum())
        res["limitations_sample"] = players[0]["limitations"]
        res["data_completeness_sample"] = players[0]["data_completeness"]
        res["assumption_sample"] = players[0]["assumptions"]
        res["missing_sample"] = players[0]["missing_information"]
        res["player_sample"] = players[0]
    if games:
        res["game_sample"] = games[0]
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_sample")}, indent=1, default=str)[:9000])


if __name__ == "__main__":
    main(sys.argv[1])
