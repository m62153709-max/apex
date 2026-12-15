"""Write research/audits/<ID>.json for Phase II batch one. Numbers are read from the auditor's computed JSON files.

`uv run python -m labs.audit.phase2.verdicts_b1`  (inputs: b1_rescore, b1_rerun, bb_baseline, bb_replicate, bb_leak,
ten_baseline, int_replicate, rep_replicate)
"""
import collections
import json

from apex import ROOT
from labs.audit.family import adjust

H = ROOT / "labs" / "audit" / "phase2"


def L(name):
    return json.loads((H / f"{name}.json").read_text())


def ci(r):
    return f"{r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}]"


def main():
    res, rr, bb, rep, ten, itr, rr2 = (L(n) for n in ("b1_rescore", "b1_rerun", "bb_baseline", "bb_replicate",
                                                     "ten_baseline", "int_replicate", "rep_replicate"))
    rr = {**rr, **L("b1_rerun_players")}
    ids = list(res)
    holm = dict(zip(ids, adjust([res[i]["p"] for i in ids])[0]))
    holm_w = dict(zip(ids, adjust([res[i]["p_week"] for i in ids])[0]))

    def rerun(i):
        if i not in rr or not rr[i]["rerun"]:
            return "Lab module not rerun by the auditor (code review and rescoring only)."
        d = rr[i]["max_abs_diff"]
        return f"Lab module rerun in an isolated copy: predictions max absolute difference {d:.1e}."

    def write(i, status, replicated, indep, issues, note, method):
        r = res[i]
        checks = [rerun(i),
                  f"Own rescoring on test: primary-baseline {ci(r)}, date-clustered p={r['p']:.2g}; Holm over the "
                  f"{len(ids)} batch-one primaries p={holm[i]:.2g} (week-clustered {holm_w[i]:.2g}).", *indep]
        (ROOT / "research" / "audits" / f"{i}.json").write_text(json.dumps(
            {"id": i, "status": status, "replicated": replicated, "method": method, "checks": checks,
             "issues": issues, "note": note, "audited_at": "2026-12-15"}, indent=1))
        return status

    seen = "Test seasons had been seen by earlier APEX work; no clean holdout."
    archive = "Injury reports are a retrospective archive; publication times cannot be proven."
    done = {}

    # ---- basketball
    m_bb = ("Code review; rerun; future-perturbation tests (bb_leak.py); own stronger baselines (bb_baseline.py); "
            "for E09/E10/E15/E17/E18 an independent reimplementation (bb_replicate.py).")
    mde = {"BB-E09": .005, "BB-E10": .03, "BB-E11": .01, "BB-E12": .008, "BB-E13": .003, "BB-E14": .008,
           "BB-E15": .10}
    for i, m in mde.items():
        f = bb[i]["test"]["primary_minus_strong"]
        status = "Replicated" if f["hi"] < 0 and -f["mean"] >= m else "Inconclusive"
        ind = [f"Against the auditor's stronger simple baseline (teammate availability added): {ci(f)}; "
               f"pre-registered minimum {m} {'met' if -f['mean'] >= m else 'NOT met'}."]
        if i in rep["player"]:
            p = rep["player"][i]
            ind.append(f"Independent reimplementation, boosted-with-absences minus simple: {ci(p)}.")
        issues = ["The lab baseline ignores teammate absences, so part of the headline gain is information, not "
                  "modelling.", seen, archive]
        if i != "BB-E09" and i not in rep["player"]:
            issues.append("No independent reimplementation for this target; rerun and baseline check only.")
        if i == "BB-E15":
            issues.append("apex.metrics.quantile_crps_each weights unequal quantile levels equally, so the lab's "
                          "CRPS is not CRPS; the figures above use proper level weights.")
        note = ("Effect holds against a fairer baseline, smaller than claimed. Not Validated: no fresh holdout."
                if status == "Replicated" else
                "Lab comparison reproduces, but against a fair baseline the gain is below the pre-registered minimum.")
        done[i] = write(i, status, True, ind, issues, note, m_bb)
    done["BB-E16"] = write("BB-E16", "Inconclusive", True, ["Lab's own appeared-only rows: primary is worse."],
                           ["Gain is below the pre-registered minimum and reverses conditional on playing.", seen],
                           "Author status confirmed.", m_bb)
    for i in ("BB-E17", "BB-E18"):
        t = rep["team"][i]
        done[i] = write(i, "Replicated", True,
                        [f"Independent team model (own features): roster strength over context {ci(t['over_context'])}; "
                         f"over context plus injury adjustment {ci(t['over_injury_adjustment'])}."],
                        ["The lab baseline has no injury term; against the injury-adjusted comparator the gain is "
                         "smaller (see audit report). The injury adjustment adds nothing on top of roster strength.",
                         seen, archive],
                        "Direction and size-above-minimum reproduced independently. Not Validated: no fresh holdout.",
                        m_bb)

    # ---- tennis
    m_t = "Code review; rerun; same-information lookup baseline for E13-E16 (ten_baseline.py)."
    for i in ("TEN-E11", "TEN-E12"):
        done[i] = write(i, "Rejected", True, [], ["Gain is below the pre-registered minimum 0.002.", seen],
                        "Author rejection confirmed.", m_t)
    for i in ("TEN-E13", "TEN-E14", "TEN-E15", "TEN-E16"):
        f = ten[i]
        status = "Inconclusive" if f["hi"] < 0 else "Rejected"
        done[i] = write(i, status, True,
                        [f"Against a lookup baseline given the same win probability and serve level: {ci(f)}."],
                        ["The pre-registered baseline lacked the primary's win probability and serve strengths; the "
                         "headline gain is mostly that information.", seen],
                        ("A small gain survives, below the pre-registered minimum." if status == "Inconclusive" else
                         "No detectable gain over a same-information baseline."), m_t)

    # ---- intelligence
    m_i = "Code review; rerun; for E05 an independent baseline and parser (int_replicate.py)."
    w = itr["forecast_wind_minus_base"]
    done["INT-E05"] = write("INT-E05", "Inconclusive", True,
                            [f"Independent reimplementation: {ci(w)}; by season " +
                             ", ".join(f"{k} {v:+.3f}" for k, v in itr["by_season"].items()) + "."],
                            ["Fails Holm; sign changes by season (worse in 2024).",
                             "Coefficients fit on reanalysis wind, applied to day-ahead forecasts.",
                             "The football lab had used observed weather for these seasons."],
                            "Reproduces and clears the pre-registered rule, but too fragile to call Replicated. Score "
                            "the archived live forecasts.", m_i)
    for i in ("INT-E06", "INT-E07", "INT-E08", "INT-E09"):
        done[i] = write(i, "Inconclusive", True, [], ["CI includes zero.", seen], "Author status confirmed.", m_i)

    # ---- replications
    m_r = "Code review; rerun of the lab module; source re-read where stated in the audit report."
    e = rr2["REP-E01"]
    done["REP-E01"] = write("REP-E01", "Replicated", True,
                            [f"Independent model (own Elo and rest terms): MSE {ci(e['mse'])}, CRPS {ci(e['crps'])}."],
                            ["Pre-registered metric is MSE; the scorer reports CRPS.",
                             "Back-to-back information was already used in Phase I models.", seen],
                            "Rest terms improve margin forecasts; not Validated (seen seasons).",
                            m_r + " Independent check in rep_replicate.py.")
    e = rr2["REP-E05"]
    done["REP-E05"] = write("REP-E05", "Replicated", True,
                            [f"Independent: market minus home rate {ci(e['market_minus_homerate'])}."],
                            ["Benchmark only; says the closing market is informative, not that APEX has skill."],
                            "Reproduced.", m_r + " Independent check in rep_replicate.py.")
    e = rr2["REP-E20"]
    done["REP-E20"] = write("REP-E20", "Replicated", True,
                            [f"Independent James-Stein: MSE {ci(e['js_minus_naive_mse'])}, relative {e['relative']:+.1%}."],
                            ["Baseline (raw first-half average) is deliberately weak, as in the paper."],
                            "Reproduced; the claim is relative to the naive predictor only.",
                            m_r + " Independent check in rep_replicate.py.")
    e = rr2["REP-E24"]
    done["REP-E24"] = write("REP-E24", "Rejected", True,
                            [f"Independent, step size tuned on 2005-2011: WElo minus Elo 2012-2020 "
                             f"{ci(e['2012-2020']['welo_minus_elo_tuned_k'])}; 2021-2026 "
                             f"{ci(e['2021-2026']['welo_minus_elo_tuned_k'])}. With the paper's fixed K: "
                             f"{ci(e['2021-2026']['welo_minus_elo_fixed_k'])}."],
                            ["The recorded gain over fixed-K Elo reproduces but is a step-size artefact.",
                             "The recorded status Preliminary contradicts the lab's own control."],
                            "Rejected: no evidence that the scoreline adds information beyond a tuned K.",
                            m_r + " Independent check in rep_replicate.py.")
    simple = {
        "REP-E02": ("Inconclusive", ["CI includes zero."], "Confirmed."),
        "REP-E03": ("Inconclusive", ["Difference is far below the 0.5 MSE meaningful size; the record's "
                                     "'Preliminary' meant 'no material difference', which the leaderboard reads as a "
                                     "gain."], "Supports the paper's claim that the extensions matter little."),
        "REP-E04": ("Inconclusive", ["CI includes zero."], "Confirmed."),
        "REP-E06": ("Inconclusive", ["Effect is below the pre-registered 0.001; in-play, not pre-game."], "Confirmed."),
        "REP-E07": ("Inconclusive", ["CI includes zero."], "Confirmed."),
        "REP-E21": ("Inconclusive", ["Fails Holm; weak baseline; reverses in 2021-25."], "Confirmed."),
        "REP-E22": ("Rejected", ["Difference is about 0.014% of squared error; step-term estimates from the lineup "
                                 "sensitivity are prior-identified and were not used."],
                    "Author rejection of 'continuous forecasts no worse' confirmed; practically negligible."),
        "REP-E23": ("Rejected", ["CI includes zero and the 0.005 minimum is not met."], "Confirmed."),
        "REP-E25": ("Inconclusive", ["The saved binary record's CI includes zero, yet its status was hardcoded "
                                     "Preliminary. The three-outcome result exists only in gelo.json."],
                    "Downgraded."),
    }
    for i, (status, issues, note) in simple.items():
        done[i] = write(i, status, i in rr, [], issues, note, m_r)
    for k, v in sorted(done.items()):
        print(k, v)
    print(collections.Counter(done.values()), len(done))


if __name__ == "__main__":
    main()
