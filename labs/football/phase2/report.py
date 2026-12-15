"""Regenerate Phase II hypotheses entries, the NFL dashboard export and research/reports/football_phase2.md from
saved experiments (apex.scoring) and the plugin's current output.

uv run python -m labs.football.phase2.report
"""
import json
from datetime import datetime, timezone

from apex import EXPORT, ROOT, daily, experiment, scoring

IDS = [f"NFL-E{i}" for i in range(10, 22)]
HYP = [  # id, title, mechanism, method, experiments, min_effect
    ("NFL-H15", "A carefully tuned QB-aware Elo beats the Phase I QB-Elo", "QB priors, adaptive home field, rest",
     "Elo tuned on validation", ["NFL-E10"], -0.005),
    ("NFL-H16", "Snap-weighted injury availability adds to QB-aware Elo", "Absent regulars lower team strength",
     "logistic on Elo logit plus features", ["NFL-E11"], -0.003),
    ("NFL-H17", "Offensive-line continuity adds to QB-aware Elo", "Line cohesion affects offence",
     "logistic on Elo logit plus features", ["NFL-E11"], -0.003),
    ("NFL-H18", "Models beat tuned shrunk rate x volume for QB passing yards", "Game context and volume",
     "quantile models, walk-forward", ["NFL-E12"], "1% of baseline CRPS"),
    ("NFL-H19", "Models beat tuned shrunk rate x volume for rushing yards", "Role and script",
     "quantile models, walk-forward", ["NFL-E13"], "1% of baseline CRPS"),
    ("NFL-H20", "Models beat tuned shrunk rate x volume for receiving yards", "Role, vacated targets, skew",
     "quantile models, walk-forward", ["NFL-E14"], "1% of baseline CRPS"),
    ("NFL-H21", "Models beat tuned shrunk rate x volume for receptions", "Role and vacated targets",
     "quantile models, walk-forward", ["NFL-E15"], "1% of baseline CRPS"),
    ("NFL-H22", "Workload is predictable beyond recent volume", "Depth chart, injuries and expected script",
     "quantile and negative-binomial models", ["NFL-E16", "NFL-E17", "NFL-E18", "NFL-E19"], "1% of baseline CRPS"),
    ("NFL-H23", "Report and depth information improve p(play)", "Practice and game status signal availability",
     "xgboost vs logistic", ["NFL-E20"], -0.005),
    ("NFL-H24", "QB and receiver outcomes are positively dependent", "Shared passing volume and efficiency",
     "Gaussian copula", ["NFL-E21"], -0.003),
]


def main():
    have = [i for i in IDS if i in experiment.all_ids()]
    metas = {i: experiment.load(i)[0] for i in have}
    board = {i: scoring.score(i) for i in have}

    def line(i):
        v = board[i]["splits"]["test"]
        m = metas[i]
        key = v["loss_metric"]
        d = v["vs_baseline"][m["primary"]]
        return (v["models"][m["baseline"]][key], v["models"][m["primary"]][key], d, key)

    # ---- hypotheses
    path = ROOT / "research" / "hypotheses" / "football.json"
    hyps = [h for h in json.loads(path.read_text()) if h["id"] not in {x[0] for x in HYP}]
    for hid, title, mech, method, exps, eff in HYP:
        exps = [e for e in exps if e in metas]
        if not exps:
            continue
        found = []
        for e in exps:
            a, b, d, key = line(e)
            found.append(f"{e} {key} {a:.4f} -> {b:.4f}, diff {d['mean']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]"
                         f" ({metas[e]['status']})")
        st = [metas[e]["status"] for e in exps]
        status = st[0] if len(set(st)) == 1 else "Inconclusive"
        if hid in ("NFL-H16", "NFL-H17"):
            found.append("combined and single-group variants compared inside NFL-E11")
        hyps.append({"id": hid, "title": title, "sport": "nfl", "mechanism": mech,
                     "literature": "Standard shrinkage, quantile-regression and compound-count methods; not re-verified.",
                     "data": "nflverse 2012-2026", "method": method, "null": "No improvement over the tuned baseline",
                     "confounders": "Seen test seasons; retrospective injury files; observed weather.",
                     "metrics": [line(exps[0])[3]], "min_effect": eff, "replication": "Audit; prospective ledger.",
                     "status": status, "experiments": exps, "finding": "; ".join(found)})
    path.write_text(json.dumps(hyps, indent=1))

    # ---- scores table
    rows = []
    for i in have:
        s = board[i]["splits"]
        m = metas[i]
        for split in ("val", "test"):
            for n, v in s[split]["models"].items():
                key = s[split]["loss_metric"]
                rows.append([i, split, n, v["n"], round(v[key], 4), key,
                             round(v["coverage80"], 3) if "coverage80" in v else None])
    primary = []
    for i in have:
        a, b, d, key = line(i)
        primary.append([i, metas[i]["title"], key, round(a, 4), round(b, 4), metas[i]["primary"], round(d["mean"], 4),
                        round(d["ci95"][0], 4), round(d["ci95"][1], 4), metas[i]["status"]])

    # ---- live forecasts from the plugin (not recorded here)
    recs = daily.run_plugin("football", "forecasts")
    games = [[r["event_id"], r["event_start"], r["distribution"]["p_home"], r["distribution"]["margin_mean"],
              r["distribution"]["total_mean"]] for r in recs if r["kind"] == "game"]
    players = [r for r in recs if r["kind"] == "player"]
    plines = []
    for r in players[:60]:
        dist = r["distribution"]
        stat = next((s for s in ("pass_yds", "rec_yds", "rush_yds", "snaps") if s in dist), None)
        if stat:
            q = dist[stat]
            plines.append([r["factors"]["player"], r["factors"]["team"], r["event_id"].split(":")[0], dist["p_play"],
                           stat, q["q10"], q["q50"], q["q90"]])

    # ---- export
    p = EXPORT / "sports" / "nfl.json"
    ex = json.loads(p.read_text())
    ex["tables"] = [t for t in ex["tables"] if not t["title"].startswith("Phase II")]
    ex["tables"] += [
        {"title": "Phase II: primary vs tuned baseline (test 2022-2026, seen seasons)",
         "columns": ["experiment", "title", "metric", "baseline", "primary", "model", "delta", "ci_lo", "ci_hi",
                     "author_status"], "rows": primary, "note": "Negative delta is better. Unaudited."},
        {"title": "Phase II: current game forecasts (nfl-v2.0, not ledger records)",
         "columns": ["game", "start_utc", "p_home", "margin", "total"], "rows": games,
         "note": "logit_full and ridge models."},
        {"title": "Phase II: current player distributions (conditional on playing)",
         "columns": ["player", "team", "game", "p_play", "stat", "q10", "median", "q90"], "rows": plines,
         "note": "First 60 by expected playing time within each game day."}]
    for text in ("Player stat distributions are conditional on playing; p_play is modelled separately.",):
        if text not in ex["assumptions"]:
            ex["assumptions"].append(text)
    for text in ("Player models and tuned Elo (NFL-E10..E21) are not audited.",
                 "Player candidates exclude players without a recent snap for their current team."):
        if text not in ex["limitations"]:
            ex["limitations"].append(text)
    ex["as_of"] = datetime.now(timezone.utc).isoformat()
    p.write_text(json.dumps(ex, indent=1))

    # ---- report
    table = lambda cols, rr: "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                                       + ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rr])
    pcfg = json.loads((ROOT / "labs/football/phase2/players_config.json").read_text())
    gcfg = json.loads((ROOT / "labs/football/phase2/games_config.json").read_text())
    md = [f"# NFL Phase II report", "",
          f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `labs/football/phase2/report.py` from saved "
          "experiments (`apex.scoring`). Pre-registration: `research/reports/football_phase2_prereg.md`. All unaudited.",
          "", "## Data and splits",
          "nflverse schedules, play-by-play, weekly player stats, snap counts (2012+), injury reports, players. "
          "Validation 2018-2021, test 2022-2026 (seen in Phase I, not fresh). Sample sizes are in the tables.",
          "", "## Primary comparisons (test)",
          table(["experiment", "title", "metric", "baseline", "primary", "model", "delta", "ci_lo", "ci_hi", "status"],
                primary),
          "", "## Interpretation per experiment (copied from experiment records)",
          "\n".join(f"- **{i}** ({metas[i]['status']}): {metas[i]['interpretation']}" for i in have),
          "", "## All models",
          table(["experiment", "split", "model", "n", "loss", "metric", "coverage80"], rows),
          "", "## Frozen configurations (validation-selected)",
          "```", json.dumps({"games": gcfg, "players": pcfg}, indent=1), "```",
          "", "## What failed",
          "\n".join(f"- {i}: {metas[i]['title']} ({metas[i]['status']})" for i in have
                    if metas[i]["status"] != "Preliminary") or "- none",
          "- The tuned QB-Elo improved strongly on validation and did not carry over to test (NFL-E10): about 450 "
          "evaluations on four seasons overfit. The ledger keeps the audited logit_full.",
          "", "## Prospective plugin",
          f"`labs/football/prospective.py` (nfl-v2.0): {len(games)} game and {len(players)} player records offered at "
          "generation time. Nothing was recorded to the ledger by this lab. Game p_home: logit_full (NFL-E02, "
          "Replicated); margin/total ridge (NFL-E05/E06, Validated). Old gbm and market-free alternatives are in "
          "factors.alternative_p_home.",
          "", "## Limitations",
          "- 2025-26 injury files have no timestamps; earlier stamps are last-modified times, not archives.",
          "- Observed (not forecast) weather in history; neutral values prospectively.",
          "- New signings and rookies without a snap are not forecast. Depth charts were not used.",
          "- Workload for passing assumes the announced starter. CRPS uses nine quantiles.",
          "- Many comparisons without multiplicity correction.",
          "", "## Next actions",
          "- Independent audit of NFL-E10..E21; score the ledger after games.",
          "- Forecast weather, timestamped injury archive, joint team-level passing simulation."]
    (ROOT / "research" / "reports" / "football_phase2.md").write_text("\n".join(md) + "\n")
    for r in primary:
        print(r)
    print("games", len(games), "players", len(players))


if __name__ == "__main__":
    main()
