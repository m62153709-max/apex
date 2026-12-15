"""Write research/hypotheses/football.json and research/reports/football.md. All numbers come from apex.scoring."""
import json
from pathlib import Path

import pandas as pd

from apex import ROOT, experiment, ledger, scoring
from labs.football.games import compare, status

HERE = Path(__file__).resolve().parent
LIT = {
    "rating": "Stern (1991) margin-normality; Glickman & Stern (1998) state-space NFL ratings; FiveThirtyEight NFL Elo. "
              "Background knowledge, not re-verified in this session.",
    "epa": "Yurko, Ventura & Horowitz (2019) nflWAR; nflfastR expected points. Background knowledge, not re-verified.",
    "none": "No specific source consulted.",
}


def main():
    sc = {f"NFL-E0{i}": scoring.score(f"NFL-E0{i}") for i in range(1, 10)}
    meta = {k: experiment.load(k)[0] for k in sc}
    test = {k: v["splits"]["test"] for k, v in sc.items()}
    disc = json.loads((HERE / "discrete_margin.json").read_text())

    def cmp_(eid, base, prim):
        m, df = experiment.load(eid)
        return compare(df, m["task"], base, prim)

    def txt(label, c):
        return f"{label}: {c['mean']:+.4f} [95% CI {c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], n={c['n']}"

    hyps = []

    def add(n, title, mechanism, lit, method, null, eid, metric, effect, parts, st, confounders):
        hyps.append({"id": f"NFL-H{n:02d}", "title": title, "sport": "nfl", "mechanism": mechanism,
                     "literature": LIT[lit], "data": "nflverse schedules, pbp, stats_player 2006-2026",
                     "method": method, "null": null, "confounders": confounders, "metrics": [metric],
                     "min_effect": effect, "replication": "Auditor re-run of run_command; 2027 season prospectively.",
                     "status": st, "experiments": [eid], "finding": "; ".join(parts)})

    def primary(eid):
        return test[eid]["vs_baseline"][meta[eid]["primary"]], meta[eid]["status"]

    def simple(n, title, mech, lit, method, eid, metric, effect, conf):
        c, st = primary(eid)
        add(n, title, mech, lit, method, "No improvement over baseline", eid, metric, effect,
            [txt(f"{meta[eid]['primary']} minus {meta[eid]['baseline']} ({metric}, test)", c)], st, conf)

    def removal(n, title, mech, lit, group, extra_total=False):
        """Ablation: a group helps if removing it raises test loss with a CI above zero."""
        c = cmp_("NFL-E02", "logit_full", f"logit_no_{group}")
        st = ("Preliminary" if c["ci95"][0] > 0 else "Rejected" if c["mean"] <= 0 else "Inconclusive")
        parts = [txt("win log loss change when removed (positive = helps)", c),
                 txt("margin CRPS change when removed", cmp_("NFL-E05", "ridge_margin", f"ridge_no_{group}"))]
        if extra_total:
            parts.append(txt("total CRPS change when removed", cmp_("NFL-E06", "ridge_total", f"ridge_no_{group}")))
        add(n, title, mech, lit, "Walk-forward ablation", "Group adds nothing", "NFL-E02", "log_loss", "CI excludes 0",
            parts, st, "Correlated with Elo and QB features.")

    simple(1, "Elo beats the constant home win rate", "Results reveal team strength", "rating", "Elo walk-forward",
           "NFL-E01", "log_loss", -0.010, "Changing home advantage (2020).")
    for n, title, mech, name in ((2, "Margin of victory improves Elo", "Margin carries more information than W/L", "elo_nomov"),
                                 (3, "Offseason regression improves Elo", "Roster turnover", "elo_noregress")):
        c = cmp_("NFL-E01", "elo", name)
        add(n, title, mech, "rating", "Elo ablation", "No change", "NFL-E01", "log_loss", "CI excludes 0",
            [txt(f"{name} minus elo (positive = component helps)", c)],
            "Preliminary" if c["ci95"][0] > 0 else "Rejected" if c["mean"] <= 0 else "Inconclusive",
            "Ablated model not re-tuned.")
    removal(4, "Opponent-adjusted EPA/success adds to Elo and record", "Play-level efficiency is less noisy than scores",
            "epa", "epa")
    simple(5, "Starting-QB value adjustment improves Elo", "The starter drives team strength changes", "rating",
           "Elo plus QB value delta", "NFL-E04", "log_loss", -0.005, "Observed starter from schedule file.")
    removal(6, "QB features add to the full model", "Backup starts are not priced by team history", "epa", "qb")
    removal(7, "Rest differential matters", "Recovery and preparation time", "none", "rest")
    removal(8, "Travel distance and time zones matter", "Fatigue and body clock", "none", "travel")
    removal(9, "Weather and roof matter", "Wind and cold suppress passing and scoring", "none", "weather", True)
    simple(10, "Gradient boosting beats logistic regression", "Interactions and nonlinearity", "none",
           "xgboost vs logistic on identical features", "NFL-E03", "log_loss", -0.005, "Small sample per season.")
    c = disc["delta_logscore"]
    simple(11, "Key-number margin distribution beats a Gaussian", "Scoring comes in 3s and 7s", "rating",
           "Reweighted discretised Gaussian", "NFL-E07", "log_loss", -0.005, "Rule changes shift key numbers.")
    hyps[-1]["finding"] += "; " + txt("exact-margin log score change", {**c}) + "; " + txt("discrete CRPS change", disc["delta_crps"])
    simple(12, "Efficiency, QB and roof/wind predict totals better than league average",
           "Offence/defence quality and conditions", "epa", "Ridge on total", "NFL-E06", "crps", -0.10,
           "Observed rather than forecast weather.")
    simple(13, "Context-aware model beats rolling mean for QB passing yards", "Opponent, game script and shrinkage",
           "none", "Ridge walk-forward", "NFL-E08", "crps", -1.0, "Listed starter; injuries during the game.")
    simple(14, "Usage-aware model beats rolling mean for receiving yards", "Targets and share are stabler than yards",
           "none", "Ridge walk-forward", "NFL-E09", "crps", -0.3, "Conditions on a stat line.")
    for eid, m_ in meta.items():
        assert any(h in m_["hypothesis_ids"] for h in [x["id"] for x in hyps]), eid
    (ROOT / "research" / "hypotheses").mkdir(exist_ok=True)
    (ROOT / "research" / "hypotheses" / "football.json").write_text(json.dumps(hyps, indent=1))

    # ---- report
    md = ["# NFL research report (2026-12-13)", "",
          "Generated by `labs/football/report.py`. Numbers come from `apex.scoring` and saved predictions.", "",
          "## Data", "nflverse-data (CC-BY-4.0): schedules/results 2006-2026, play-by-play 2006-2026, weekly player stats.",
          "Train 2006-2017, validation 2018-2021, test 2022-2026 (2026 partial). Pre-registration and amendments: "
          "`research/reports/football_prereg.md`.", "", "## Experiments (test split)"]
    for eid, m_ in meta.items():
        loss = test[eid]["loss_metric"]
        md += ["", f"### {eid} {m_['title']} ({m_['status']})", "",
               "| model | n | " + loss + " | other |", "|---|--:|--:|---|"]
        for name, v in test[eid]["models"].items():
            other = ", ".join(f"{k} {v[k]:.3f}" for k in ("brier", "accuracy", "ece", "mae", "coverage50", "coverage80",
                                                         "coverage95") if k in v)
            md.append(f"| {name} | {v['n']:,} | {v[loss]:.4f} | {other} |")
        md += ["", m_["interpretation"]]
    md += ["", "## Key-number (discrete) margin distribution, separate metric", "```", json.dumps(disc, indent=1), "```",
           "## Hypotheses", "| id | status | title |", "|---|---|---|"]
    md += [f"| {h['id']} | {h['status']} | {h['title']} |" for h in hyps]
    fc = [r for r in ledger.forecasts() if r["model_version"] == "nfl-gamemodel-v1.0"]
    md += ["", f"## Prospective forecasts ({len(fc)} records in the ledger)",
           "| game | start (UTC) | p_home | margin | total |", "|---|---|--:|--:|--:|"]
    md += [f"| {r['event_id']} | {r['event_start'][:16]} | {r['distribution']['p_home']:.3f} | "
           f"{r['distribution']['margin_mean']:+.1f} | {r['distribution']['total_mean']:.1f} |" for r in fc]
    md += ["", "Data currency at forecast time: " + fc[0]["data_completeness"],
           "BUF at GB (2026 week 14) had started and was excluded. Week 15 forecasts for BUF, GB, JAX and PIT predate "
           "their week 14 results.", "",
           "## What failed",
           "- No model matched the closing moneyline, spread or total.",
           "- Gradient boosting was best on validation but worse than logistic on test; the ledger still uses it because "
           "that rule was registered in advance.",
           "- Rest, travel and weather/roof showed no win-probability value; EPA added nothing measurable once Elo, record "
           "and QB were present.",
           "- First E08 run included listed QBs who never appeared (amendment in the pre-registration).", "",
           "## Limitations",
           "- Starting QB comes from the schedule file and is occasionally not the actual starter.",
           "- Historical weather is observed, not forecast; most 2026 games have no temperature.",
           "- No injuries beyond QB (the intelligence lab studies them). Travel coordinates are approximate and hand-entered.",
           "- One validation window; several hyperparameters (EWMA half-life, home advantage) sit on grid edges.",
           "- Player distributions are Gaussian and condition on appearing; receiving yards are skewed.",
           "- About 13 experiments and ablations without multiplicity correction: treat marginal intervals cautiously.", "",
           "## Next actions",
           "- Independent audit; score ledger forecasts after results post.",
           "- Re-run forecasts under a new model version once week 14 is complete.",
           "- Add intelligence-lab injury features, forecast weather and skewed player distributions.", ""]
    (ROOT / "research" / "reports" / "football.md").write_text("\n".join(md))
    print(pd.DataFrame(hyps)[["id", "status", "finding"]].to_string(index=False, max_colwidth=230))


if __name__ == "__main__":
    main()
