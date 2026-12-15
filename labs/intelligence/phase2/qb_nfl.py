"""INT-E08/E09: how much NFL quarterback value is knowable before kickoff?

QB ratings reuse the football lab's definition (labs.football.features); this module only changes WHICH
quarterback is assumed to start. uv run python -m labs.intelligence.phase2.qb_nfl
"""
import json

import numpy as np
import pandas as pd

from apex import ROOT
from labs.football import features as F

from ..common import elo, tune_elo, predict
from ..nfl import D, SPLIT, TEAM
from .common import compare, save

OUT = ("Out", "Doubtful")


def injuries(g):
    """{(game_id, team): {qb gsis_id: status}} using only rows stamped before kickoff."""
    inj = pd.concat([pd.read_parquet(D / f"injuries_{y}.parquet") for y in range(2013, 2025)])
    inj = inj[inj.position.eq("QB")].copy()
    inj["team"] = inj.team.replace(TEAM)
    inj["ts"] = pd.to_datetime(inj.date_modified, utc=True, errors="coerce")
    long = pd.concat([g[["game_id", "season", "week", "kickoff", f"{s}_team"]].rename(columns={f"{s}_team": "team"})
                      for s in ("home", "away")])
    inj = inj.merge(long, on=["season", "week", "team"])
    inj = inj[inj.ts < inj.kickoff].sort_values("ts").drop_duplicates(["game_id", "gsis_id"], keep="last")
    out = {}
    for x in inj.itertuples():
        out.setdefault((x.game_id, x.team), {})[x.gsis_id] = x.report_status
    return out


def qb_table(g, inj, qb_stats, cfg):
    """Per game and side: QB value and change from the team's recent value under each knowledge level."""
    dec, k, prior = 0.5 ** (1 / cfg["qb_hl"]), cfg["qb_k"], cfg["qb_prior"]
    Q, hist, avg, rows, counts = {}, {}, {}, [], {"team_games": 0, "prev": 0, "report": 0}

    def val(q):
        s, n = Q.get(q, (0.0, 0.0))
        return (s + k * prior) / (n + k)

    for x in g.itertuples():
        row = {"game_id": x.game_id}
        actual = {"home": x.home_qb_id, "away": x.away_qb_id}
        for side in ("home", "away"):
            team = getattr(x, f"{side}_team")
            h = hist.setdefault(team, [])  # (actual starter, {qb: dropbacks}, {qb: status}) per past game
            now = inj.get((x.game_id, team), {})
            prev = h[-1][0] if h else None
            exp = prev
            if h:
                starts = [s for s, _, _ in h[-16:]]
                usual = max(set(starts), key=lambda q: (starts.count(q), max(i for i, s in enumerate(starts) if s == q)))
                if usual != prev and h[-1][2].get(usual) in OUT and usual in now and now[usual] not in OUT:
                    exp = usual
                if now.get(exp) in OUT:
                    alt = [q for _, db, _ in reversed(h[-32:]) for q in sorted(db, key=db.get, reverse=True)
                           if q != exp and now.get(q) not in OUT]
                    exp = alt[0] if alt else None
            base = avg.get(team)
            for name, q in (("prev", prev), ("report", exp), ("actual", actual[side])):
                v = val(q)
                row[f"{side}_{name}_qb"] = v
                row[f"{side}_{name}_qbd"] = v - (base if base is not None else v)
            if h and not np.isnan(x.margin):
                counts["team_games"] += 1
                counts["prev"] += prev == actual[side]
                counts["report"] += exp == actual[side]
        rows.append(row)
        if np.isnan(x.margin):
            continue
        stats = {q: (e, n) for q, e, n in qb_stats.get(x.game_id, [])}
        for side in ("home", "away"):
            team, q = getattr(x, f"{side}_team"), actual[side]
            v = val(q)
            avg[team] = v if team not in avg else 0.8 * avg[team] + 0.2 * v
            mine = {p: n for p, (_, n) in stats.items() if p in team_qbs.get((x.game_id, team), {p})}
            hist[team].append((q, mine, inj.get((x.game_id, team), {})))
        for q, (e, n) in stats.items():
            s0, n0 = Q.get(q, (0.0, 0.0))
            Q[q] = (s0 * dec + e, n0 * dec + n)
    return pd.DataFrame(rows), counts


team_qbs = {}


def dropback_teams():
    """{(game_id, team): {passer ids}} so a backup search never picks the opponent's quarterback."""
    for y in F.YEARS:
        p = pd.read_parquet(F.path("pbp", f"play_by_play_{y}.parquet"),
                            columns=["game_id", "posteam", "qb_dropback", "passer_id"])
        p = p[(p.qb_dropback == 1) & p.passer_id.notna() & p.posteam.notna()]
        p["posteam"] = p.posteam.replace(TEAM)
        for (gid, team), ids in p.groupby(["game_id", "posteam"]).passer_id.unique().items():
            team_qbs[gid, team] = set(ids)


def main():
    g = F.load_games()
    g = g[g.season <= 2024].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(TEAM)
    g["kickoff"] = (pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"))
                    .dt.tz_localize("America/New_York").dt.tz_convert("UTC"))
    g["margin"] = g.result
    g = g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    cfg = json.loads((ROOT / "labs" / "football" / "config.json").read_text())["team"]
    _, qb_stats = F.load_pbp_agg()
    dropback_teams()
    tab, counts = qb_table(g, injuries(g), qb_stats, cfg)
    g = g.merge(tab, on="game_id", validate="1:1")

    e = g.rename(columns={"home_team": "home", "away_team": "away"}).assign(neutral=g.location.eq("Neutral"))
    tr = e[e.season <= 2018].reset_index(drop=True)
    par = tune_elo(tr, tr.season >= 2013, ks=(12, 16, 20, 25, 32), hfas=(35, 48, 60))
    g["elo"] = elo(e, **par) / 100
    g["rest"] = (g.home_rest - g.away_rest).clip(-7, 7) / 7
    for n in ("prev", "report", "actual"):
        g[f"d_{n}_qb"] = g[f"home_{n}_qb"] - g[f"away_{n}_qb"]
        g[f"d_{n}_qbd"] = g[f"home_{n}_qbd"] - g[f"away_{n}_qbd"]
    g = g[g.season.isin(SPLIT) & g.margin.notna()].copy()
    g["split"] = g.season.map(SPLIT)
    g["event_id"], g["event_time"] = g.game_id, g.kickoff
    base = ["elo", "rest"]
    specs = {"no_qb": base, "previous_starter": base + ["d_prev_qb", "d_prev_qbd"],
             "report_starter": base + ["d_report_qb", "d_report_qbd"],
             "actual_starter": base + ["d_actual_qb", "d_actual_qbd"]}
    hit = {"team_games": int(counts["team_games"]), "previous_starter_correct": round(float(counts["prev"] / counts["team_games"]), 4),
           "report_starter_correct": round(float(counts["report"] / counts["team_games"]), 4)}
    for task, eid, mine in (("binary", "INT-E08", -0.002), ("continuous", "INT-E09", -0.03)):
        preds = predict(g, specs, task, ["val", "test"])
        t = preds[preds.split == "test"]
        secondary = {"starter_accuracy_all_seasons_2006_2024": hit,
                     "previous_minus_no_qb": compare(t, "previous_starter", "no_qb", task),
                     "report_minus_no_qb": compare(t, "report_starter", "no_qb", task),
                     "actual_minus_report": compare(t, "actual_starter", "report_starter", task),
                     "actual_minus_previous": compare(t, "actual_starter", "previous_starter", task),
                     "val_report_minus_previous": compare(preds[preds.split == "val"], "report_starter", "previous_starter", task)}
        changed = set(g.event_id[(g.d_report_qb - g.d_prev_qb).abs() > 1e-9])
        secondary["test_games_where_expectation_differs"] = compare(t[t.event_id.isin(changed)], "report_starter",
                                                                    "previous_starter", task)
        meta = {
            "id": eid, "sport": "NFL",
            "title": "Injury-report-informed expected QB vs previous starter (" +
                     ("home win)" if task == "binary" else "home margin)"),
            "hypothesis_ids": ["INT-H14"], "task": task,
            "dataset": {"sources": ["nflverse games.csv", "nflverse injuries", "nflverse play-by-play"],
                        "n_train": int((g.split == "train").sum()), "n_val": int((preds.split == "val").sum()),
                        "n_test": len(t), "train_period": "2013-2018", "val_period": "2019-2021",
                        "test_period": "2022-2024", "secondary": secondary},
            "models": {k: {"description": "linear model on " + ", ".join(v), "params": {"elo": par, "qb": cfg},
                           "complexity": len(v)} for k, v in specs.items()},
            "baseline": "previous_starter", "primary": "report_starter",
            "ablations": [{"removed": "all QB information", "model": "no_qb", "note": ""},
                          {"added": "actual starter (hindsight)", "model": "actual_starter", "note": "upper bound"}],
            "weaknesses": "test seasons seen in Phase I; date_modified is a retrospective stamp; benchings, IR returns "
                          "and announced switches without an injury listing are invisible to the report rule; QB "
                          "rating hyper-parameters were tuned by the football lab on 2019-21, this lab's validation "
                          "years; no market benchmark here.",
            "next_action": "test announced-starter and depth-chart snapshots from the prospective archive",
            "run_command": "uv run python -m labs.intelligence.phase2.qb_nfl",
        }
        save(meta, preds, mine)
        print(secondary)


if __name__ == "__main__":
    main()
