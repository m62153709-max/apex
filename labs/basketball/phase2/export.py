"""Add Phase II tables (scored results, today's player forecasts) to artifacts/export/sports/nba.json."""
import json
from datetime import datetime, timezone

from apex import ROOT, daily, experiment, scoring

PATH = ROOT / "artifacts" / "export" / "sports" / "nba.json"
IDS = [f"BB-E{i:02d}" for i in range(9, 19)]
TITLES = ("Phase II test results (2025-2027)", "players")


def results_table():
    rows = []
    for i in IDS:
        meta, _ = experiment.load(i)
        s = scoring.score(i)["splits"]["test"]
        m, c = s["loss_metric"], s["vs_baseline"][meta["primary"]]
        rows.append([i, meta["title"], s["models"][meta["primary"]]["n"], m, meta["baseline"],
                     round(s["models"][meta["baseline"]][m], 5), meta["primary"],
                     round(s["models"][meta["primary"]][m], 5), round(c["mean"], 5),
                     f"[{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]", meta["status"]])
    return {"title": TITLES[0], "columns": ["id", "experiment", "n", "loss", "baseline", "baseline loss", "primary",
                                             "primary loss", "delta", "95% CI", "author status"],
            "rows": rows, "note": "Computed by apex.scoring; unaudited. Player scores are unconditional."}


def players_table():
    recs = [r for r in daily.run_plugin("basketball", "forecasts") if r["kind"] == "player"]
    rows = []
    for r in recs:
        d = r["distribution"]
        rows.append([r["description"], r["event_start"], r["factors"]["injury_status"], d["p_play"]]
                    + [d[s]["mean"] for s in ("min", "pts", "reb", "ast", "fg3a", "fg3m")]
                    + [d["pts"]["q10"], d["pts"]["q90"]])
    return {"title": "players", "columns": ["player and game", "start (UTC)", "injury status", "p_play", "min", "pts",
                                            "reb", "ast", "3PA", "3PM", "pts q10", "pts q90"],
            "rows": rows, "note": f"Forecasts generated {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}; means and "
            "quantiles are conditional on playing. Not ledger records; research only, not betting advice."}


def main():
    d = json.loads(PATH.read_text())
    d["tables"] = [t for t in d["tables"] if t["title"] not in TITLES] + [results_table(), players_table()]
    d["as_of"] = f"{datetime.now(timezone.utc):%Y-%m-%d} (Phase II)"
    stale = ["Player models are scored conditional on the player appearing",
             "Simulator and ledger do not know today's injuries"]
    add = ["The simulator does not know today's injuries unless the user marks players out; Phase II ledger forecasts "
           "use the official injury report",
           "Phase I player experiments are conditional on appearing; Phase II player experiments are unconditional with "
           "a participation model"]
    d["limitations"] = [x for x in d["limitations"] if x not in stale + add] + add
    PATH.write_text(json.dumps(d, indent=1))
    print("tables", [t["title"] for t in d["tables"]], len(d["tables"][-1]["rows"]))


if __name__ == "__main__":
    main()
