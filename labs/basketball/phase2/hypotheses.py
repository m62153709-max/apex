"""Write Phase II hypotheses (BB-H17..H23) from apex.scoring output and the absence analysis."""
import json

import numpy as np

from apex import ROOT, experiment, scoring
from labs.basketball.phase2.data import OUT

PATH = ROOT / "research" / "hypotheses" / "basketball.json"


def line(exp_id):
    meta, _ = experiment.load(exp_id)
    s = scoring.score(exp_id)["splits"]["test"]
    m, c = s["loss_metric"], s["vs_baseline"][meta["primary"]]
    return (f"{exp_id}: {meta['primary']} {s['models'][meta['primary']][m]:.5f} vs {meta['baseline']} "
            f"{s['models'][meta['baseline']][m]:.5f} {m}, delta {c['mean']:+.5f} [{c['ci95'][0]:+.5f}, "
            f"{c['ci95'][1]:+.5f}], n={s['models'][meta['primary']]['n']}"), meta["status"]


def shift(a, who, stat):
    e = a[who][stat]
    return f"{stat} {e['shift']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}] (n={e['n']}, resid sd ratio {e['sd_ratio']})"


def combine(statuses):
    if all(s == "Preliminary" for s in statuses):
        return "Preliminary"
    if all(s == "Rejected" for s in statuses):
        return "Rejected"
    return "Inconclusive"


def entry(i, title, mechanism, data, method, null, metrics, min_effect, experiments, status, finding, confounders):
    return {"id": f"BB-H{i}", "title": title, "sport": "nba", "mechanism": mechanism,
            "literature": "Common in public sports analytics; no specific source verified here.", "data": data,
            "method": method, "null": null, "confounders": confounders, "metrics": metrics, "min_effect": min_effect,
            "replication": "Chronological test block already seen in Phase I; awaiting audit and prospective scores.",
            "status": status, "experiments": experiments, "finding": finding}


def main():
    ab = json.loads((OUT / "absence.json").read_text())
    d, r = ab["discovery_2019_2024"], ab["replication_2025_2027"]
    ex = {e: line(e) for e in ["BB-E09", "BB-E10", "BB-E11", "BB-E12", "BB-E13", "BB-E14", "BB-E15", "BB-E16",
                               "BB-E17", "BB-E18"]}
    text = lambda ids: " | ".join(ex[i][0] for i in ids)

    def positive(a, who, stat, minimum):
        return a[who][stat]["ci95"][0] > 0 and a[who][stat]["shift"] >= minimum

    h17 = all(positive(x, "teammate_bench", "min", 0.5) and positive(x, "teammate_starters", "use", 0.3) for x in (d, r))
    h21 = all(positive(x, "opponents", "pts", 0.2) for x in (d, r))
    h22 = all(x[w]["pts"]["sd_ratio"] >= 1.05 for x in (d, r) for w in ("teammate_bench", "teammate_starters"))
    new = [
        entry(17, "A missing high-usage player raises teammates' minutes and usage", "Minutes and possessions are redistributed",
              "injury reports 1h before tip + box scores", "residual from a no-injury projection, star Out vs not",
              "zero shift", "mean residual minutes, usage events, points", "0.5 min (bench), 0.3 usage events (starters)", [],
              "Preliminary" if h17 else "Inconclusive",
              "; ".join(f"{lab}: starters {shift(x, 'teammate_starters', 'min')}, {shift(x, 'teammate_starters', 'use')}, "
                        f"{shift(x, 'teammate_starters', 'pts')}; bench {shift(x, 'teammate_bench', 'min')}, "
                        f"{shift(x, 'teammate_bench', 'use')}, {shift(x, 'teammate_bench', 'pts')}"
                        for lab, x in (("2019-2024", d), ("2025-2027", r))),
              "blowouts, long absences already in trailing averages"),
        entry(18, "Boosted minutes x boosted rate with availability beats a tuned shrunk EW rate x minutes",
              "Nonlinear role changes and teammate availability", "player box scores + injury reports", "BB-E10..E15",
              "no CRPS gain", "CRPS", "see prereg", [f"BB-E{i}" for i in range(10, 16)],
              combine([ex[f"BB-E{i}"][1] for i in range(10, 16)]), text([f"BB-E{i}" for i in range(10, 16)]),
              "shared participation model; test seasons previously seen"),
        entry(19, "Shared minutes and a game factor improve the pts+reb+ast distribution over independence",
              "Stats of one player are positively correlated through playing time", "player box scores", "BB-E16",
              "independent convolution is as good", "CRPS, coverage", 0.03, ["BB-E16"], ex["BB-E16"][1], text(["BB-E16"]),
              "unconditional CRPS dilutes the effect with did-not-play rows"),
        entry(20, "Roster-aware strength (expected minutes x impact) beats the tuned team baseline",
              "Team ratings lag roster changes", "injury reports + box scores", "BB-E17/E18", "no gain",
              "log loss, CRPS", "0.003 / 0.03", ["BB-E17", "BB-E18"], combine([ex["BB-E17"][1], ex["BB-E18"][1]]),
              text(["BB-E17", "BB-E18"]), "impact values are box-score based; report timing"),
        entry(21, "Opponents score more when a high-usage player is out (defence/pace effect)",
              "Weaker lineup, more opponent possessions or easier matchups", "injury reports + box scores",
              "opponent residual points", "zero shift", "points residual", "0.2 points per player", [],
              "Preliminary" if h21 else "Inconclusive",
              "; ".join(f"{lab}: {shift(x, 'opponents', 'pts')}, {shift(x, 'opponents', 'min')}"
                        for lab, x in (("2019-2024", d), ("2025-2027", r))),
              "a star's absence also removes his offence, which lowers pace"),
        entry(22, "Teammates' points distributions widen when a high-usage player is out", "Uncertain role allocation",
              "as BB-H17", "residual sd ratio", "ratio 1", "sd ratio", "1.05", [], "Preliminary" if h22 else "Inconclusive",
              "; ".join(f"{lab}: starters sd ratio {x['teammate_starters']['pts']['sd_ratio']}, bench "
                        f"{x['teammate_bench']['pts']['sd_ratio']}" for lab, x in (("2019-2024", d), ("2025-2027", r))),
              "higher means imply higher variance mechanically; no interval computed"),
        entry(23, "Official injury status plus history predicts participation far better than recency alone for logistic",
              "Direct availability information", "injury reports + box scores", "BB-E09 xgboost vs logistic",
              "no gain", "log loss", 0.005, ["BB-E09"], ex["BB-E09"][1], text(["BB-E09"]), "report publication times"),
    ]
    new[-1]["title"] = "A boosted participation model beats a logistic model on status and recent participation"
    old = [h for h in json.loads(PATH.read_text()) if int(h["id"].split("H")[1]) < 17]
    PATH.write_text(json.dumps(old + new, indent=1))
    for h in new:
        print(h["id"], h["status"], h["title"])


if __name__ == "__main__":
    main()
