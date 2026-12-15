"""Writes research/hypotheses/replication_a.json from the saved REP experiment records."""
import json
from apex import EXPERIMENTS, ROOT

H = [  # id, experiment, title, sport, mechanism, literature, method, null, min_effect
    ("REP-H01", "REP-E01", "Back-to-back/rest terms improve NBA margin forecasts", "nba", "fatigue", ["LIT-027"], "decay ridge + Entine rest dummies", "no MSE gain", "0.3 MSE"),
    ("REP-H02", "REP-E02", "East/west jet lag adds beyond rest", "nba", "circadian misalignment", ["LIT-A01"], "body-clock indicators on top of rest", "no MSE gain", "0.3 MSE"),
    ("REP-H03", "REP-E03", "Team variances or AR(1) strengths do not materially beat static OLS", "nba", "time-varying strength", ["LIT-055"], "OLS vs het vs state space", "|difference| < 0.5 MSE", "0.5 MSE"),
    ("REP-H04", "REP-E04", "NFL rest categories improve margin forecasts", "nfl", "preparation/rest", ["LIT-A02"], "decay ridge + MNF/mini/bye", "no MSE gain", "0.3 MSE"),
    ("REP-H05", "REP-E05", "De-vigged NFL moneylines are calibrated probabilities", "nfl", "market aggregation", ["LIT-052"], "recalibration test", "recalibration gains >0.003", "0.003 log loss"),
    ("REP-H06", "REP-E06", "Free-throw streak state adds to shrunk ability", "nba", "hot hand", ["LIT-033"], "logistic increment", "no log-loss gain", "0.001 log loss"),
    ("REP-H07", "REP-E07", "Beta-transformed linear pool beats the best single source", "nba", "forecast combination", ["LIT-008"], "BLP vs best single", "no log-loss gain", "0.002 log loss"),
]


def main():
    out = []
    for hid, eid, title, sport, mech, lit, method, null, eff in H:
        e = json.loads((EXPERIMENTS / f"{eid}.json").read_text())
        out.append({"id": hid, "title": title, "sport": sport, "mechanism": mech, "literature": lit,
                    "data": e["dataset"]["sources"], "method": method, "null": null, "confounders": e["weaknesses"],
                    "metrics": ["see apex.scoring"], "min_effect": eff, "replication": f"research/replications/{lit[0]}.md",
                    "status": e["status"], "experiments": [eid], "finding": e["interpretation"]})
    (ROOT / "research" / "hypotheses" / "replication_a.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
