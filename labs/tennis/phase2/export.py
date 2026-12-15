"""Add Phase II results to the tennis export and hypotheses; replace the simulator only if the state-space
posterior means beat the Phase I serve/return estimates on VALIDATION (winner log loss and games CRPS, both tours).

  uv run python -m labs.tennis.phase2.export
"""
import json
import math
import pickle

import numpy as np
import pandas as pd

from apex import EXPORT, PROCESSED, ROOT, experiment, metrics as M, scoring
from labs.tennis.phase2 import experiments as E
from labs.tennis.phase2 import model as P

SURFACES = ["Hard", "Clay", "Grass"]


def delta(eid, a, b):
    _, d = experiment.load(eid)
    d = d[d.split == "test"]
    y = d.y.to_numpy(float)
    if f"pmf__{a}" in d:
        f = lambda n: M.pmf_scores(y, np.stack(d[f"pmf__{n}"].to_numpy()).astype(float))[0]
    else:
        f = lambda n: M.log_loss_each(y, d[f"p__{n}"].to_numpy(float))
    return M.paired_bootstrap(f(a) - f(b), pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy())


def fmt(label, b):
    return f"{label} {b['mean']:+.4f} (95% CI {b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f})"


def status(bs, eff):
    if all(b["ci95"][1] < 0 and -b["mean"] >= eff for b in bs):
        return "Preliminary"
    if all(b["ci95"][0] > 0 or -b["ci95"][0] < eff for b in bs):
        return "Rejected"
    return "Inconclusive"


def hypotheses(cfgs):
    path = ROOT / "research" / "hypotheses" / "tennis.json"
    out = [h for h in json.loads(path.read_text()) if h["id"] < "TEN-H16"]
    prim = {t: cfgs[t]["totals_primary"] for t in cfgs}
    spec = [
        (16, "Dynamic Bayesian serve/return state adds to a strong logistic model",
         "Point-level skill with uncertainty carries information beyond ratings and summary features",
         "Glickman 1999; Ingram 2019; Barnett & Clarke 2005", [("TEN-E11", "logit_ss", "logit_strong"),
                                                              ("TEN-E12", "logit_ss", "logit_strong")],
         0.002, "log loss"),
        (17, "State-space serve/return point model beats margin-aware Elo on match winners",
         "Serve and return points carry more information than results", "Ingram 2019",
         [("TEN-E11", "ss_point", "strong_elo"), ("TEN-E12", "ss_point", "strong_elo")], 0.003, "log loss"),
        (18, "A point-level model with serve-skill uncertainty beats Elo-conditional history on totals",
         "Serve levels and skill gap drive set length", "Barnett & Clarke 2005",
         [("TEN-E13", prim["atp"], "elo_cond"), ("TEN-E14", prim["wta"], "elo_cond")], 0.03, "games CRPS"),
        (19, "Integrating serve-skill uncertainty improves point-model total-games forecasts",
         "Parameter and match-day uncertainty widen an over-narrow iid chain", "MATH-E22/E23 lead",
         [("TEN-E13", "ss_unc", "ss_nounc"), ("TEN-E14", "ss_unc", "ss_nounc")], 0.03, "games CRPS"),
    ]
    for n, title, mech, lit, comps, eff, metric in spec:
        bs = [delta(*c) for c in comps]
        out.append({"id": f"TEN-H{n}", "title": title, "sport": "tennis", "mechanism": mech, "literature": lit,
                    "data": "TennisMyLife ATP/WTA match files 2000-2026",
                    "method": f"Chronological test comparison {comps[0][1]} vs {comps[0][2]} (hyper-parameters on "
                              "2021-2023)", "null": "No difference", "metrics": metric, "min_effect": eff,
                    "confounders": "Test block previously seen; tournament-start dates; injuries unobserved",
                    "replication": "ATP and WTA run separately; independent audit pending",
                    "status": status(bs, eff), "experiments": [c[0] for c in comps],
                    "finding": "; ".join(fmt(f"{t} test {a} minus {b}", x) for t, (_, a, b), x
                                         in zip(("ATP", "WTA"), comps, bs))})
    path.write_text(json.dumps(out, indent=1))
    return out


def simulator(old, cfgs):
    players, tour_level, errs = [], {}, []
    for tour in ("atp", "wta"):
        _, ctx = E.prepare(tour, cfgs[tour])
        _, f = P.run_ss(P.ss_rows(ctx["d"]), cfgs[tour]["ss"], court=False)
        with open(PROCESSED / "tennis" / f"{tour}_state.pkl", "rb") as fh:
            meta = pickle.load(fh)["players"]
        tour_level[tour] = {s: P.expit(f.base_of(s)) for s in SURFACES}
        active = [(k, v) for k, v in meta.items() if v["date"] >= pd.Timestamp("2026-06-01") and v["rank"] == v["rank"]]
        rows = []
        for key, v in sorted(active, key=lambda kv: kv[1]["rank"])[:100]:
            def skill(kind, s):
                return (f.st.get((kind, key), (-cfgs[tour]["ss"]["entry"],))[0]
                        + f.st.get((kind, key, s), (0.0,))[0])
            rows.append({"name": v["name"], "tour": tour.upper(), "raw": {s: (skill("s", s), skill("r", s))
                                                                         for s in SURFACES},
                         "rank_at_last_match": int(v["rank"]), "last_match_week": f"{v['date']:%Y-%m-%d}"})
        for s in SURFACES:
            base, t = f.base_of(s), tour_level[tour][s]
            serve = np.array([P.expit(base + p["raw"][s][0]) - t for p in rows])
            ret = np.array([t - P.expit(base - p["raw"][s][1]) for p in rows])
            exact = np.array([[P.expit(base + a["raw"][s][0] - b["raw"][s][1]) for b in rows] for a in rows])
            errs.append(float(np.abs(t + serve[:, None] - ret[None, :] - exact).mean()))
            for p, a, b in zip(rows, serve - ret.mean(), ret - ret.mean()):
                p.setdefault("serve", {})[s] = a
                p.setdefault("return", {})[s] = round(float(b), 4)
        players += rows
    pooled = {s: (tour_level["atp"][s] + tour_level["wta"][s]) / 2 for s in SURFACES}
    for p in players:
        del p["raw"]
        for s in SURFACES:
            p["serve"][s] = round(float(p["serve"][s] + tour_level[p["tour"].lower()][s] - pooled[s]), 4)
    return {**old, "surfaces": SURFACES, "tour_spw": {s: round(pooled[s], 4) for s in SURFACES},
            "players": players}, float(np.mean(errs))


def main():
    cfgs = json.loads(E.CFG.read_text())
    hyps = hypotheses(cfgs)
    path = EXPORT / "sports" / "tennis.json"
    x = json.loads(path.read_text())
    x["as_of"] = "2026-12-14"
    gate = {t: c["export_gate"] for t, c in cfgs.items()}
    wins = all(g["ss_export"][k] < g["p1_point"][k] for g in gate.values() for k in g["p1_point"])
    note = "Simulator NOT replaced: state-space means did not beat Phase I estimates on every validation metric."
    if wins:
        x["simulator"], err = simulator(x["simulator"], cfgs)
        note = ("Simulator ratings are Phase II state-space posterior means (replaced because they beat the Phase I "
                "estimates on 2021-2023 validation winner log loss and games CRPS on both tours). It omits "
                "uncertainty and court effects; converting logit skills to the additive contract moves a serve-point "
                f"probability by {err:.4f} on average.")
        x["limitations"] = [s for s in x["limitations"] if not s.startswith(("The simulator uses", "Raw Markov"))]
        x["limitations"].append("The simulator uses point estimates only; it is not the logistic match-win model or "
                                "the uncertainty-integrated totals model, and is overconfident in lopsided matchups.")
    x["limitations"] = [s for s in x["limitations"] if not s.startswith(("Simulator ratings", "Simulator NOT"))]
    x["limitations"].append(note)
    ids = [i for i in experiment.all_ids() if i.startswith("TEN-") and i >= "TEN-E11"]
    board = {i: scoring.score(i) for i in ids}
    rows = []
    for i, sc in board.items():
        meta = experiment.load(i)[0]
        t = sc["splits"]["test"]
        loss = t["loss_metric"]
        d, base, prim = t["vs_baseline"][meta["primary"]], meta["baseline"], meta["primary"]
        rows.append([i, meta["title"], t["models"][prim]["n"], loss, base, round(t["models"][base][loss], 4), prim,
                     round(t["models"][prim][loss], 4), round(d["mean"], 4),
                     f"{d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f}", meta["status"]])
    title = "Phase II experiments (test 2024-2026, previously seen)"
    x["tables"] = [t for t in x["tables"] if t["title"] not in (title, "Hypotheses")]
    x["tables"] += [{"title": title, "columns": ["id", "experiment", "n", "loss", "baseline", "baseline loss",
                                                 "primary", "primary loss", "delta", "95% CI", "status"],
                     "rows": rows, "note": "Negative delta means the primary model is better. Not audited."},
                    {"title": "Hypotheses", "columns": ["id", "title", "status", "finding"],
                     "rows": [[h["id"], h["title"], h["status"], h["finding"]] for h in hyps], "note": ""}]
    path.write_text(json.dumps(x, indent=1, allow_nan=False, default=float))
    print(gate, wins, note, sep="\n")
    for i, sc in board.items():
        print(i, json.dumps({k: {m: round(v, 4) for m, v in s.items()} for k, s in
                             sc["splits"]["test"]["models"].items()}))
    for h in hyps[-4:]:
        print(h["id"], h["status"], h["finding"])


if __name__ == "__main__":
    main()
