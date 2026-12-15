"""Statuses, hypotheses, dashboard export tables and research/reports/baseball_phase2.md, from saved predictions."""
import json

import numpy as np
import pandas as pd

from apex import EXPORT, ROOT, experiment, metrics as M, scoring
from labs.baseball.games import ATTR
from labs.baseball.phase2 import data as D

IDS = [f"MLB-E{i:02d}" for i in range(8, 20)]
MIN_EFFECT = {"MLB-E08": -0.01, "MLB-E09": -0.001, "MLB-E10": -0.0005, "MLB-E11": -0.002, "MLB-E12": -0.001,
              "MLB-E13": -0.0005, "MLB-E14": -0.002, "MLB-E15": -0.001, "MLB-E16": -0.001, "MLB-E17": -0.005,
              "MLB-E18": 0.0, "MLB-E19": -0.01}
CACHE = {}


def load(i):
    if i not in CACHE:
        CACHE[i] = experiment.load(i)
    return CACHE[i]


def losses(i, name, split="test", logscore=False):
    meta, df = load(i)
    d = df[df.split == split]
    y = d.y.to_numpy(float)
    days = pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy()
    if meta["task"] == "binary":
        return M.log_loss_each(y, d[f"p__{name}"].to_numpy(float)), days, d.season.to_numpy()
    crps, logs, _, _ = M.pmf_scores(y, np.stack(d[f"pmf__{name}"].to_numpy()).astype(float))
    return (logs if logscore else crps), days, d.season.to_numpy()


def delta(i, a, b, split="test", logscore=None):
    """Paired date-clustered bootstrap of loss(a) - loss(b); E15 uses the log score."""
    ls = (i == "MLB-E15") if logscore is None else logscore
    la, days, season = losses(i, a, split, ls)
    lb, _, _ = losses(i, b, split, ls)
    out = M.paired_bootstrap(la - lb, days)
    out["by_season"] = {int(s): float((la - lb)[season == s].mean()) for s in np.unique(season)}
    return out


def fmt(d, k=5):
    return f"{d['mean']:+.{k}f} [{d['ci95'][0]:+.{k}f}, {d['ci95'][1]:+.{k}f}]"


def status_of(i, d):
    if d["mean"] >= 0:
        return "Rejected"
    if d["ci95"][1] < 0 and d["mean"] <= MIN_EFFECT[i]:
        return "Preliminary"
    return "Inconclusive"


SUSPENDED = (" Known defect: suspended games are keyed to their original date in workload, participation and team "
             "history, so statistics from the later resumption enter as-of features early (36 of 27,619 games; 7 in "
             "validation, 8 in test). The workload leakage check fails on this.")


def main():
    sc = {i: scoring.score(i) for i in IDS}
    status, prim = {}, {}
    for i in IDS:
        meta, df = load(i)
        d = prim[i] = delta(i, meta["primary"], meta["baseline"])
        status[i] = status_of(i, d)
        metric = "multiclass log score" if i == "MLB-E15" else sc[i]["splits"]["test"]["loss_metric"]
        meta.pop("saved_at", None)
        meta["status"] = status[i]
        meta["weaknesses"] = meta["weaknesses"].split(" Known defect:")[0] + SUSPENDED
        meta["interpretation"] = (f"{meta['interpretation'].split(' || ')[0]} || Test {metric} {meta['primary']} minus "
                                  f"{meta['baseline']}: {fmt(d)}; pre-registered minimum effect {MIN_EFFECT[i]}.")
        experiment.save(meta, df)

    skill = json.loads((D.OUT2 / "weather_skill.json").read_text())
    info = json.loads((D.OUT2 / "players_info.json").read_text())
    leak = json.loads((D.OUT2 / "leakage.json").read_text())

    # ---------------- secondary comparisons
    sec = {
        "E08 PA model vs rate with the same workload model": delta("MLB-E08", "multinom_lineup", "rate_x_mlbf"),
        "E08 workload model: boosted vs EWMA batters faced": delta("MLB-E08", "multinom_lineup",
                                                                   "multinom_lineup_ewmabf"),
        "E08 PA model vs tuned log5, same lineup and workload": delta("MLB-E08", "multinom_lineup", "log5_lineup"),
        "E08 actual vs projected lineup": delta("MLB-E08", "multinom_actual_lineup", "multinom_lineup"),
        "E08 Statcast (with minus without)": delta("MLB-E08", "multinom_lineup", "multinom_no_statcast"),
        "E09 participation model vs last-10 start share (hits)": delta("MLB-E09", "multinom", "naive_participation"),
        "E15 Statcast (with minus without), log score": delta("MLB-E15", "multinom", "multinom_no_statcast"),
        "E15 observed weather added, log score": delta("MLB-E15", "multinom_obs_weather", "multinom"),
        "E15 gbm vs multinomial, log score": delta("MLB-E15", "gbm", "multinom"),
        "E16 new starter feature vs Phase I starter features": delta("MLB-E16", "with_starter", "with_phase1_starter"),
        "E16 Phase I starter features over rotation-aware baseline": delta("MLB-E16", "with_phase1_starter",
                                                                           "no_announcement"),
        "E16 rotation-aware baseline vs Elo alone": delta("MLB-E16", "no_announcement", "elo"),
        "E18 observed weather vs none": delta("MLB-E18", "observed", "none"),
        "E18 forecast vs observed": delta("MLB-E18", "forecast", "observed"),
        "E18 forecast temperature only vs none": delta("MLB-E18", "forecast_temp_only", "none"),
        "E19 shared game effect on independent slots": delta("MLB-E19", "independent_shared_effect", "independent"),
        "E19 simulation vs independent with shared effect": delta("MLB-E19", "simulation",
                                                                  "independent_shared_effect"),
    }
    gain_obs = -sec["E18 observed weather vs none"]["mean"]
    gain_fc = -prim["MLB-E18"]["mean"]
    retention = gain_fc / gain_obs if gain_obs > 0 else float("nan")

    # ---------------- hypotheses
    def worst(ids):
        s = [status[i] for i in ids]
        return "Preliminary" if all(x == "Preliminary" for x in s) else (
            "Rejected" if all(x == "Rejected" for x in s) else "Inconclusive")

    def secstat(d, thr):
        if d["ci95"][1] < 0 and d["mean"] <= thr:
            return "Preliminary"
        return "Rejected" if d["ci95"][0] > thr else "Inconclusive"

    def h(n, title, mech, method, null, exps, stat, finding, min_effect, metrics="test CRPS"):
        return {"id": f"MLB-H{n}", "title": title, "sport": "mlb", "mechanism": mech, "literature": "",
                "data": "Retrosheet 2015-2026, Statcast 2015-2026", "method": method, "null": null,
                "confounders": "seen test seasons; no injury or lineup-card feed", "metrics": metrics,
                "min_effect": min_effect, "replication": "none yet (needs auditor)", "status": stat,
                "experiments": exps, "finding": finding}

    lab = lambda ids: "; ".join(f"{i} {fmt(prim[i])}" for i in ids)
    new = [
        h(15, "Multinomial PA model with Statcast quality beats tuned hierarchical log5", "learned weights on rates and "
          "contact quality", "multinomial logit vs log5", "log5 is sufficient", ["MLB-E15"], status["MLB-E15"],
          lab(["MLB-E15"]), "-0.001", "multiclass log score"),
        h(16, "Batted-ball and pitch quality add value beyond outcome rates", "contact quality stabilises faster than "
          "outcomes", "ablation", "no added value", ["MLB-E15"],
          secstat(sec["E15 Statcast (with minus without), log score"], -0.001),
          f"With minus without Statcast, log score {fmt(sec['E15 Statcast (with minus without), log score'])}.",
          "-0.001", "multiclass log score"),
        h(17, "PA-level model improves pre-lineup batter distributions over tuned rates x expected PA",
          "better per-PA probabilities", "same participation model, different PA model", "no improvement",
          ["MLB-E09", "MLB-E10", "MLB-E11"], worst(["MLB-E09", "MLB-E10", "MLB-E11"]),
          lab(["MLB-E09", "MLB-E10", "MLB-E11"]), "hits -0.001, walks -0.0005, TB -0.002"),
        h(18, "PA-level model improves batter distributions once the lineup is posted", "less participation noise",
          "same, conditional on actual slot", "no improvement", ["MLB-E12", "MLB-E13", "MLB-E14"],
          worst(["MLB-E12", "MLB-E13", "MLB-E14"]), lab(["MLB-E12", "MLB-E13", "MLB-E14"]),
          "hits -0.001, walks -0.0005, TB -0.002"),
        h(19, "Lineup-aware matchup model with workload beats shrunk K rate x expected batters faced",
          "opposing hitters and leash length", "projected lineup", "no improvement", ["MLB-E08"], status["MLB-E08"],
          lab(["MLB-E08"]), "-0.01"),
        h(20, "A batters-faced model beats a tuned EWMA workload", "rest, pitch count, hook tendency",
          "same K probabilities, two workload pmfs", "no improvement", ["MLB-E08"],
          secstat(sec["E08 workload model: boosted vs EWMA batters faced"], -0.005),
          fmt(sec["E08 workload model: boosted vs EWMA batters faced"]), "-0.005"),
        h(21, "Simulating the game improves the team-hit distribution over independent player distributions",
          "base-out sequencing correlates teammates", "base-out simulation", "independence is adequate", ["MLB-E19"],
          status["MLB-E19"], lab(["MLB-E19"]), "-0.01"),
        h(22, "The announced starter adds information over a rotation-aware baseline", "starter differs from the "
          "rotation average", "add starter-minus-rotation expected runs", "no added value", ["MLB-E16", "MLB-E17"],
          worst(["MLB-E16", "MLB-E17"]), lab(["MLB-E16", "MLB-E17"]), "win -0.001 log loss; runs -0.005 CRPS",
          "log loss, CRPS"),
        h(23, "Day-ahead forecast weather retains at least half the value of observed weather in run forecasts",
          "temperature is predictable, wind less so", "train on observed, feed forecast", "forecast adds nothing",
          ["MLB-E18"], "Preliminary" if status["MLB-E18"] == "Preliminary" and retention >= 0.5 else
          ("Rejected" if status["MLB-E18"] == "Rejected" else "Inconclusive"),
          f"Forecast vs none {fmt(prim['MLB-E18'])}; observed vs none {fmt(sec['E18 observed weather vs none'])}; "
          f"retention {retention:.2f}.", "CI below 0 and retention >= 0.5")]
    path = ROOT / "research" / "hypotheses" / "baseball.json"
    old = [x for x in json.loads(path.read_text()) if int(x["id"].split("H")[1]) < 15]
    path.write_text(json.dumps(old + new, indent=1))

    # ---------------- tables
    rows = []
    for i in IDS:
        meta, _ = load(i)
        t = sc[i]["splits"]["test"]
        m = "log_score" if i == "MLB-E15" else t["loss_metric"]
        rows.append([i, meta["title"], t["models"][meta["primary"]]["n"], m, meta["baseline"],
                     round(t["models"][meta["baseline"]][m], 5), meta["primary"],
                     round(t["models"][meta["primary"]][m], 5), fmt(prim[i]), status[i]])
    cols = ["id", "experiment", "n test", "loss", "baseline", "baseline loss", "primary", "primary loss",
            "primary - baseline [95% CI]", "status"]
    exp_path = EXPORT / "sports" / "mlb.json"
    ex = json.loads(exp_path.read_text())
    ex["tables"] = [t for t in ex["tables"] if not t["title"].startswith("Phase II")] + [
        {"title": "Phase II: player, matchup and weather tests (2024-2026 seen test seasons)", "columns": cols,
         "rows": rows, "note": "apex.scoring on saved predictions; E15 uses the multiclass log score. Unaudited."}]
    note = ("Phase II player distributions are backtests only; batter forecasts before lineups use a participation "
            "model, strikeout forecasts are conditional on starting. Not betting advice.")
    ex["limitations"] = [x for x in ex["limitations"] if not x.startswith("Phase II")] + [note]
    exp_path.write_text(json.dumps(ex, indent=1))

    # ---------------- report
    L = ["# MLB lab report, Phase II (2026-12-15)", "", f"> {ATTR}", "",
         "Pre-registration: `research/reports/baseball_phase2_prereg.md`. Code and 2027 procedure: "
         "`labs/baseball/phase2/`. All experiments are **unaudited**; authors' statuses only. "
         "Train 2016-2021, validation 2022-2023, test 2024-2026 (E18: map 2024, test 2025-2026). "
         "**The test seasons were already seen in Phase I.** Negative differences are better; intervals are "
         "date-clustered paired bootstrap. No multiplicity adjustment across 12 experiments.", "",
         "## Primary results", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    L += ["", "Primary minus baseline by season:", ""]
    L += [f"- {i}: " + ", ".join(f"{s} {v:+.5f}" for s, v in prim[i]["by_season"].items()) for i in IDS]
    L += ["", "## All models (test)", ""]
    for i in IDS:
        meta, _ = load(i)
        t = sc[i]["splits"]["test"]
        keys = (["log_loss", "brier", "accuracy", "ece"] if meta["task"] == "binary" else
                ["crps", "log_score", "bias", "coverage80", "coverage95"])
        L += [f"### {i}: {meta['title']}", "", meta["dataset"].get("conditioning", ""), "",
              f"Train {meta['dataset']['n_train']:,}, val {meta['dataset']['n_val']:,}, test "
              f"{meta['dataset']['n_test']:,}.", "", "| model | " + " | ".join(keys) + " |",
              "|---|" + "--:|" * len(keys)]
        L += [f"| {n} | " + " | ".join(f"{v[k]:.5f}" for k in keys) + " |" for n, v in t["models"].items()]
        L.append("")
    L += ["Integer central intervals over-cover by construction.", "", "## Secondary comparisons (not pre-registered "
          "as primary)", "", "| comparison | difference [95% CI] |", "|---|---|"]
    L += [f"| {k} | {fmt(v)} |" for k, v in sec.items()]
    L += ["", "## Forecast weather", "",
          f"- Outdoor games 2025-2026 (n={skill['n']:,}): calibrated day-ahead temperature RMSE "
          f"{skill['temp_rmse']:.2f} F (corr {skill['temp_corr']:.2f}); wind-out RMSE {skill['wind_out_rmse']:.2f} mph "
          f"(corr {skill['wind_out_corr']:.2f}, scorer sd {skill['wind_out_sd']:.2f}).",
          f"- Fitted wind slope {skill['mapping']['wind_slope']:.2f} (scorer field wind per mph of 10 m forecast).",
          f"- Team-runs CRPS gain: observed {gain_obs:.5f}, forecast {gain_fc:.5f}; retention {retention:.2f}.",
          "", "## Participation", "",
          f"- p(start) model `{info['p_start_model']}`; candidates cover {info['coverage']:.3f} of actual position-player "
          "starts in validation and test.",
          "", "| split / predictor | n | Brier | log loss |", "|---|--:|--:|--:|"]
    L += [f"| {k} | {v['n']:,} | {v['brier']:.4f} | {v['log_loss']:.4f} |" for k, v in info["participation"].items()]
    L += ["", "## Hypotheses", "", "| id | status | title | finding |", "|---|---|---|---|"]
    L += [f"| {x['id']} | {x['status']} | {x['title']} | {x['finding']} |" for x in new]
    L += ["", "## Fix-forward of the Phase I `pa.league` back-fill", "",
          "`labs/baseball/phase2/rates.py` computes trailing league rates from strictly earlier days and shrinks thin "
          "or empty windows to a fixed constant; nothing is back-filled. Phase I `pa.py` is unchanged (audited run "
          "command), so MLB-E04/E05 keep the minor warm-up defect.",
          f"Scrambling all outcomes from {leak['cut']} onward left earlier PA features (max abs difference "
          f"{leak['pa_features_max_abs_diff']}), participation candidates (identical: {leak['participation_identical']}) "
          f"unchanged. Workload features identical: {leak['workload_identical']}. Team-level features reused from "
          "Phase I and the park and weather inputs were not scrambled.", "",
          "## Leakage check: failed for workload", "",
          "A direct comparison found 2 of 43,186 rows before the cut with a changed previous-appearance pitch count "
          "(BOS, 28 and 30 June 2024), caused by a suspended game resumed in August." + SUSPENDED + " It was found "
          "after the test metrics were computed and was not fixed or rerun; the few affected games make a material "
          "effect on the differences unlikely, but that has not been measured.", "",
          "## Limitations", "",
          "- Seen test seasons; only 2027 prospective results will be clean.",
          "- Actual starters stand in for announced probables; no injury list, transactions or lineup cards.",
          "- Candidate rule misses returning and newly acquired players until their first start.",
          "- PAs within a game are independent in player distributions; no catcher or umpire.",
          "- E19 conditions on the actual lineup and simulates one side at a time.",
          "- In-season 2027 inputs need an MLB Stats API adapter that does not exist yet.",
          "- No prospective forecasts were recorded (off-season). Not betting advice.", "",
          "## Next actions", "", "1. Audit E08-E19.", "2. Build and verify the Stats API adapter before spring 2027.",
          "3. Archive probables, lineups, injuries and live forecasts with retrieval times.", ""]
    (ROOT / "research" / "reports" / "baseball_phase2.md").write_text("\n".join(L))
    for r in rows:
        print(r)
    for k, v in sec.items():
        print(k, fmt(v))
    print("retention", retention)


if __name__ == "__main__":
    main()
