"""Write research/hypotheses/mathematics.json and research/reports/mathematics.md from scorer output.

Run after the other mathematics modules: uv run python -m labs.mathematics.report
"""
import json

import numpy as np

from apex import EXPORT, ROOT, experiment
from apex.scoring import score
from labs.mathematics.common import HERE


def result(i):
    m = experiment.load(i)[0]
    s = score(i)["splits"]["test"]
    b, p = s["models"][m["baseline"]], s["models"][m["primary"]]
    return m, s, b, p, s["vs_baseline"][m["primary"]], s["loss_metric"]


def short(i):
    m, s, b, p, d, k = result(i)
    return f"{i} {m['sport']} {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] ({m['status']})"


def overall(ids):
    st = [experiment.load(i)[0]["status"] for i in ids]
    if all(x == "Rejected" for x in st):
        return "Rejected"
    if sum(x == "Preliminary" for x in st) > len(st) / 2:
        return "Preliminary"
    return "Inconclusive"


def ids(a, b):
    return [f"MATH-E{i:02d}" for i in range(a, b + 1)]


def main():
    sim = json.loads((HERE / "results_sim.json").read_text())
    tails = sim["tails"]
    under = [t for t in tails if t["diff_ci95"][0] > 0]
    over = [t for t in tails if t["diff_ci95"][1] < 0]
    conv = sim["convergence"]
    ratio = [c["empirical_se"] / c["binomial_se"] for c in conv]
    se10k = max(c["empirical_se"] for c in conv if c["N"] == 10000)
    common = {"literature": [], "replication": "Independent audit; further test seasons.",
              "data": "Saved lab predictions, nflverse, sportsdataverse, tennis/MLB lab features"}

    def hyp(n, title, sport, mechanism, method, null, confounders, metrics, min_effect, status, exps, finding):
        return {"id": f"MATH-H{n:02d}", "title": title, "sport": sport, "mechanism": mechanism, "method": method,
                "null": null, "confounders": confounders, "metrics": metrics, "min_effect": min_effect,
                "status": status, "experiments": exps, "finding": finding, **common}

    groups = [
        (1, "Post-hoc recalibration improves the labs' primary win models", "all", "Residual miscalibration on val persists",
         "Platt fitted on val (isotonic/beta secondary)", "No log-loss change", "Calibration drift; model refits", "log loss", "0.002", ids(1, 9)),
        (2, "Ensembling lab win models beats each primary", "all", "Partly independent errors",
         "Log-opinion pool fitted on val (stacking secondary)", "No log-loss change", "Highly correlated members", "log loss", "0.002", ids(10, 15)),
        (3, "A Kalman margin rating beats tuned Elo", "nfl,nba", "Explicit uncertainty sets adaptive update size",
         "Kalman filter tuned on val", "Same loss as tuned Elo", "Tuning budget asymmetry", "log loss, CRPS", "0.002 / 0.05 pts", ids(16, 19)),
        (4, "Rating uncertainty improves margin intervals", "nfl,nba", "Early-season ratings are less certain",
         "Constant sd vs sd with x'Px, same mean", "No CRPS change", "Outcome noise dominates", "CRPS, coverage", "0.05 pts", ids(20, 21)),
        (5, "Serve-skill uncertainty improves the tennis simulator", "tennis", "Point estimates overstate the skill gap",
         "Gaussian mixture over gap, tau on val", "tau=0 is as good", "Equivalent to probability shrinkage", "log loss", "0.002", ids(22, 23)),
        (6, "Mean uncertainty improves the runs simulator", "mlb", "Team and starter multipliers are estimates",
         "Lognormal mean mixture, tau on val", "tau=0 is as good", "NegBin r already absorbs noise", "CRPS, log score", "0.005", ids(24, 24)),
    ]
    H = [hyp(n, t, s, me, mt, nu, c, mtr, mn, overall(e), e, "; ".join(short(i) for i in e))
         for n, t, s, me, mt, nu, c, mtr, mn, e in groups]
    H.append(hyp(7, "Simulators under-predict extreme margins and runs", "nfl,nba,ncaam,mlb", "Outcome tails are heavier than assumed",
                 "Test exceedance frequency vs model probability, date bootstrap", "Frequencies agree",
                 "Many thresholds, correlated; blowout tactics", "exceedance difference", "CI excludes 0 (descriptive)",
                 "Preliminary" if len(under) > len(tails) / 2 else ("Rejected" if not under else "Inconclusive"),
                 ["MATH-E17", "MATH-E19"],
                 f"{len(under)} of {len(tails)} tail statistics under-predicted, {len(over)} over-predicted; see report table."))
    H.append(hyp(8, "Monte Carlo error follows the binomial N^-1/2 law and 10k draws give SE below 0.5 points", "all",
                 "Independent draws", "Replicated simulation vs exact probability", "SE deviates from sqrt(p(1-p)/N)",
                 "Finite replicate count", "standard error", "ratio within 0.8-1.2; SE(10k)<=0.005",
                 "Preliminary" if 0.8 <= min(ratio) and max(ratio) <= 1.2 and se10k <= 0.005 else "Inconclusive", [],
                 f"empirical/binomial SE ratio {min(ratio):.2f}-{max(ratio):.2f}; largest SE at N=10,000 is {se10k:.4f}."))
    (ROOT / "research" / "hypotheses" / "mathematics.json").write_text(json.dumps(H, indent=1))

    L = ["# Mathematics and simulation lab", "",
         "Generated by `uv run python -m labs.mathematics.report` from apex.scoring output and results_sim.json.",
         "All results are unaudited. Pre-registration: `mathematics_prereg.md`.", "",
         "## Experiments (test split; delta = primary minus baseline, negative is better)", "",
         "| ID | Sport | Experiment | n | metric | baseline | primary | delta [95% CI] | status |",
         "|---|---|---|--:|---|--:|--:|---|---|"]
    for i in ids(1, 24):
        m, s, b, p, d, k = result(i)
        L.append(f"| {i} | {m['sport']} | {m['title']} | {p['n']:,} | {k} | {b[k]:.4f} | {p[k]:.4f} | "
                 f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {m['status']} |")
    L += ["", "## Secondary models (test loss)", "", "| ID | " + "model: loss |", "|---|---|"]
    for i in ids(1, 23):
        m, s, b, p, d, k = result(i)
        L.append(f"| {i} | " + ", ".join(f"{n}: {v[k]:.4f}" for n, v in s["models"].items()) + " |")
    L += ["", "## Interval coverage (test)", "", "| ID | model | cov50 | cov80 | cov95 |", "|---|---|--:|--:|--:|"]
    for i in ["MATH-E17", "MATH-E19", "MATH-E20", "MATH-E21", "MATH-E24"]:
        for n, v in result(i)[1]["models"].items():
            L.append(f"| {i} | {n} | {v['coverage50']:.3f} | {v['coverage80']:.3f} | {v['coverage95']:.3f} |")
    L += ["", "## Discrete scores for count outcomes (test)", "",
          "Integer outcomes; use PIT coverage, not Gaussian coverage, for totals and runs.", "",
          "| series | n | CRPS | log score | PIT50 | PIT80 | PIT95 |", "|---|--:|--:|--:|--:|--:|--:|"]
    for n, v in sim["discrete_test"].items():
        L.append(f"| {n} | {v['n']:,} | {v['crps']:.4f} | {v['log_score']:.4f} | {v['pit_coverage50']:.3f} | "
                 f"{v['pit_coverage80']:.3f} | {v['pit_coverage95']:.3f} |")
    for tour in ("atp", "wta"):
        lo, hi = sim["discrete_test"][f"{tour}_games_uncertain"]["log_score_delta_ci95"]
        L.append(f"\n{tour.upper()} total games, log score with minus without uncertainty, 95% CI [{lo:+.4f}, {hi:+.4f}].")
    L += ["", "Tennis match winner: compare `markov_uncertain` with `lab_markov_recal` in the secondary-model table. "
          "Plain recalibration achieves the same or better, so the uncertainty term acts as probability shrinkage there; "
          "the added value is in the total-games distribution."]
    L += ["", "## Tail behaviour (test)", "", "| model | statistic | n | observed | predicted | obs-pred 95% CI |",
          "|---|---|--:|--:|--:|---|"]
    for t in tails:
        L.append(f"| {t['model']} | {t['statistic']} | {t['n']:,} | {t['observed']:.4f} | {t['predicted']:.4f} | "
                 f"[{t['diff_ci95'][0]:+.4f}, {t['diff_ci95'][1]:+.4f}] |")
    L += ["", "These use the lab/MATH predictive distributions, not the current-rating dashboard simulators, which "
          "cannot be backtested as exported.",
          f"MLB home/away residual correlation on test: {sim['mlb_home_away_residual_corr']:+.3f}.", "",
          "## Monte Carlo convergence", "", "| simulator | quantity | N | reps | exact | mean | empirical SE | binomial SE |",
          "|---|---|--:|--:|--:|--:|--:|--:|"]
    for c in conv:
        L.append(f"| {c['simulator']} | {c['quantity']} | {c['N']:,} | {c['reps']} | {c['exact']:.4f} | "
                 f"{c['mean_estimate']:.4f} | {c['empirical_se']:.5f} | {c['binomial_se']:.5f} |")
    pred = json.loads((EXPORT / "predictability.json").read_text())
    L += ["", "## Cross-sport predictability (artifacts/export/predictability.json)", "",
          "Skill = 1 - model loss / naive loss on each sport's test split.", "",
          "| sport | source | n | naive | log-loss skill | Brier skill | rating-only skill | accuracy | score target | CRPS skill |",
          "|---|---|--:|---|--:|--:|--:|--:|---|--:|"]
    for r in pred["rows"]:
        L.append(f"| {r['sport']} | {r['source_experiment']} {r['model']} | {r['n']:,} | {r['naive']} | "
                 f"{r['log_loss_skill']:.3f} | {r['brier_skill']:.3f} | {r['rating_log_loss_skill']:.3f} | "
                 f"{r['accuracy']:.3f} | {r['score_target']} | {r['score_crps_skill']:.3f} |")
    L += ["", "Comparability caveats:", ""] + [f"- {c}" for c in pred["caveats"]]
    L += ["", "## Hypotheses", ""] + [f"- {h['id']} ({h['status']}): {h['title']}" for h in H]
    L += ["", "## Limitations", "",
          "- Source test blocks had already been scored by the labs; lab models were chosen with knowledge of val.",
          "- About 24 comparisons, no multiplicity correction.",
          "- INT and BB-E08 use different split windows from the other NBA/NFL experiments; not pooled into ensembles.",
          "- Kalman filter uses margins only (no QB, injury or rest inputs).", "",
          "## Next actions", "",
          "- Audit the MATH records; re-run after any lab model is revised (run order: recal_ensemble, statespace, "
          "simstudy, predictability, report)."]
    (ROOT / "research" / "reports" / "mathematics.md").write_text("\n".join(L) + "\n")
    print("\n".join(f"{h['id']} {h['status']}: {h['finding']}" for h in H))


if __name__ == "__main__":
    main()
