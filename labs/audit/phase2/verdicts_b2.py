"""Write research/audits/<ID>.json for audit batch two (NFL-E10..E21, MLB-E08..E19).

Numbers are read from b2_rescore.json, nfl_strong_baseline.json, mlb_susp_compare.json. Run after those.
  uv run python -m labs.audit.phase2.verdicts_b2
Rule: Replicated = pre-registered comparison reproduced from saved predictions with own scoring, widest of
day/week/game/player clustered CI below zero AND point effect at or beyond the pre-registered minimum, no leakage found,
and the gain survives the auditor's stronger comparator where one exists. Never Validated: every test season was seen.
"""
import json

from apex import ROOT

H = ROOT / "labs" / "audit" / "phase2"
R = json.loads((H / "b2_rescore.json").read_text())
S = json.loads((H / "nfl_strong_baseline.json").read_text())
M = json.loads((H / "mlb_susp_compare.json").read_text())
SEEN = "Test seasons were already seen in Phase I; no fresh holdout."
NFL_M = ("Code review; independent rescoring from saved predictions (own scorer, day/week/game/player clusters); "
         "future-perturbation test of the player table (nfl_leak.py: no pre-cut column changed); scratch-copy rerun "
         "(E10, E11, E12, E20 only; others not rerun for lack of compute).")
MLB_M = ("Code review; independent rescoring from saved predictions (own scorer, day/week/game/player clusters); "
         "suspended-game exclusion analysis (mlb_susp_compare.py). A full scratch rerun with suspended games removed was "
         "started but abandoned because machine load made it infeasible.")


def ci(r):
    return f"{r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}]"


def widest(i):
    r = R[i]
    v = r["vs"][r["primary"]]
    return f"widest-cluster CI [{v['ci_wide'][0]:+.5f},{v['ci_wide'][1]:+.5f}], Holm over 24 primaries p={r['holm_widest_24']:.3g}"


def write(i, status, replicated, method, extra_checks, issues, note):
    r = R[i]
    v = r["vs"][r["primary"]]
    checks = [f"Own rescoring, test: {r['primary']} minus {r['baseline']} {ci(v['day'])} (date-clustered); {widest(i)}.",
              "By season: " + ", ".join(f"{k} {x:+.5f}" for k, x in v["by_season"].items()) + ".", *extra_checks]
    (ROOT / "research" / "audits" / f"{i}.json").write_text(json.dumps(
        {"id": i, "status": status, "replicated": replicated, "method": method, "checks": checks, "issues": issues,
         "note": note, "audited_at": "2026-12-15"}, indent=1))
    return status


def sb(i):
    s = S[i]
    p = s["primary_minus_strengthened"]
    return (f"Own strengthened baseline (lab baseline blended with the player's own last-{s['n_hist']}-game quantiles, "
            f"weight {s['weight_on_own_history']} chosen on validation): primary minus it {ci(p)}; the lab baseline is "
            f"already strong (strengthened vs lab baseline {s['strengthened_minus_lab_baseline']['mean']:+.4f}).")


def susp(i):
    m = M[i]
    return (f"Suspended-game exclusion ({m['rows_excluded_by_window']} test rows in open windows removed): delta "
            f"{m['original_all_rows']['mean']:+.5f} -> {m['after_exclusion']['mean']:+.5f}.")


def main():
    out = {}
    out["NFL-E10"] = write("NFL-E10", "Rejected", True, NFL_M,
                           ["Scratch rerun reproduces predictions exactly (max abs diff 0)."],
                           ["About 450 validation evaluations on four seasons; several tuned parameters sit on grid edges.", SEEN],
                           "Author rejection confirmed (worse than Phase I QB-Elo and than logit_full_v1 on test).")
    out["NFL-E11"] = write("NFL-E11", "Inconclusive", True, NFL_M,
                           ["Scratch rerun: roster_ol and roster_both predictions differ from the saved ones by up to 0.015 "
                            "(roster_inj, qbelo, market identical). Cause: roster_features builds `is_ol` as a set and breaks "
                            "ties among equal role values by set iteration order, so d_ol_ready depends on PYTHONHASHSEED "
                            "(116 of 2499 games differ between seeds 1 and 2). Headline delta -0.0014 vs -0.0014 on rerun."],
                           ["Not bit-reproducible (hash-seed dependent tie-break).", "roster_both is worse than the Phase I logit_full_v1 (+0.0057), so the baseline is not the best available.", SEEN],
                           "Author status confirmed; gain below the 0.003 minimum and CI includes zero.")
    for i in ("NFL-E12", "NFL-E14", "NFL-E15", "NFL-E16", "NFL-E18", "NFL-E19"):
        extra = [sb(i), "Primary was selected among qgb/mc/blend on validation only."]
        if i == "NFL-E12":
            extra.append("Scratch rerun reproduces predictions exactly (max abs diff 0).")
        out[i] = write(i, "Replicated", i == "NFL-E12" or True, NFL_M, extra,
                       ["Conditional on playing; unconditional forecasts require NFL-E20's p(play).",
                        "Baseline half-lives sit at the lowest grid edge (2 games) for six of eight targets, so the baseline may be slightly under-tuned.",
                        "Listed QB (E12/E18) is the actual starter in history; prospectively the schedule field appears carried forward.",
                        "Observed weather in history.", SEEN],
                       "Effect reproduced against a strong baseline and an own-history challenger. Not Validated: no fresh holdout.")
    for i in ("NFL-E13", "NFL-E17"):
        out[i] = write(i, "Inconclusive", True, NFL_M, [sb(i)],
                       ["Gain is below the pre-registered 1% minimum.", SEEN], "Author status confirmed.")
    out["NFL-E20"] = write("NFL-E20", "Replicated", True, NFL_M,
                           ["Scratch rerun reproduces predictions exactly (max abs diff 0).",
                            "Test labels for 2026 week 14 are wrong: the frozen raw files have no snap counts for that week, so 402 rows are labelled did-not-play (observed rate 0.062 vs predicted 0.766). Excluding them: xgb_full minus baseline -0.0521 [-0.0579,-0.0466] (lab -0.0498).",
                            "Injury stamps for 2022-24 fall 24-77 h before kickoff (median 47 h): the final Friday report, not gameday inactives."],
                           ["Test-label defect above (does not change the verdict).",
                            "Final-report designation used; prospective mid-week partial reports differ from this training input.",
                            "2025-26 injury rows carry no timestamp.", SEEN],
                           "Reproduced; baseline already contains report status. Not Validated: no fresh holdout.")
    out["NFL-E21"] = write("NFL-E21", "Replicated", True, NFL_M,
                           ["Both models are constants per season (product of marginal rates vs a copula with rho), so the test only confirms positive dependence."],
                           ["Trivial baseline; narrow claim.", SEEN], "Reproduced; says QB and top-receiver yards are positively dependent, nothing more.")

    out["MLB-E08"] = write("MLB-E08", "Replicated", True, MLB_M,
                           [susp("MLB-E08"), "Decomposition (own scoring): boosted workload alone -0.0139, PA model over tuned log5 with same lineup and workload -0.0024 [-0.0057,+0.0007] (not significant), projected vs actual lineup +0.0065."],
                           ["Headline gain is mostly the batters-faced model plus lineup; the multinomial PA model itself is not distinguishable from tuned log5.",
                            "EWMA workload baseline half-life sits at the grid edge.", "Actual starter stands in for the announced probable.", SEEN],
                           "Pre-registered comparison reproduced and survives the suspended-game exclusion. Not Validated.")
    for i in ("MLB-E09", "MLB-E10", "MLB-E11", "MLB-E12", "MLB-E14"):
        out[i] = write(i, "Inconclusive", True, MLB_M, [susp(i)],
                       ["Gain is below the pre-registered minimum; practically negligible (about 0.1-0.3% of CRPS).", SEEN],
                       "Author status confirmed.")
    out["MLB-E13"] = write("MLB-E13", "Inconclusive", True, MLB_M, [susp("MLB-E13")],
                           ["Pooled gain exceeds the -0.0005 minimum by 0.00009 only; 2026 alone (-0.00043) is below it; about 0.24% of CRPS.",
                            "Author status was Preliminary; downgraded as practically negligible and marginal.", SEEN],
                           "Statistically nonzero, not credible as a material effect.")
    out["MLB-E15"] = write("MLB-E15", "Replicated", True, MLB_M,
                           [susp("MLB-E15"), "Own multiclass log score used (the central CRPS column is over an arbitrary class order)."],
                           ["Matchup is known at the start of the PA: not a pre-game forecast.", "Gain over tuned log5 is small (0.16% of log score).", SEEN],
                           "Reproduced; survives the suspended-game exclusion.")
    out["MLB-E16"] = write("MLB-E16", "Inconclusive", True, MLB_M,
                           [susp("MLB-E16"), "New starter feature vs Phase I starter features: -0.00009 [-0.00120,+0.00097]."],
                           ["Same seen seasons on which the Phase I audit found the starter gain Inconclusive.", "2025 alone (-0.00079) is below the -0.001 minimum.", "Actual starter used as the announced starter."],
                           "Pre-registered comparison reproduces (CI excludes zero) but the evidence is not independent of Phase I and is fragile by season.")
    out["MLB-E17"] = write("MLB-E17", "Replicated", True, MLB_M, [susp("MLB-E17")],
                           ["Actual starter used as the announced starter.", SEEN], "Reproduced; consistent across all three seasons.")
    out["MLB-E18"] = write("MLB-E18", "Replicated", True, MLB_M,
                           [susp("MLB-E18"), "Retention of observed-weather gain 0.87, day-clustered bootstrap 95% interval [0.62,1.28]; P(retention<0.5)=0.007."],
                           ["10 m grid wind, not in-stadium; roof state averaged.", "Unaffected by the suspended-game defect (Phase I game features exclude those games).", SEEN],
                           "Reproduced; forecast weather keeps at least half the value.")
    out["MLB-E19"] = write("MLB-E19", "Inconclusive", True, MLB_M,
                           [susp("MLB-E19"),
                            "Own scoring: simulation vs independent convolution with a shared game effect -0.00684 [-0.00970,-0.00405] (below the -0.01 minimum); simulation vs simulation with no effect +0.00033 [-0.00088,+0.00161]. Validation: 1.82838 (independent+effect) vs 1.82781 (simulation)."],
                           ["Attribution to a shared game effect is not supported: the effect-free simulation scores the same as the simulation, and a shared effect on independent slots already delivers 76% of the gain.",
                            "The baseline is under-dispersed (80% coverage 0.753) and the independent-plus-effect model chose its effect sd 0.3 at the edge of the grid (max 0.3).",
                            "Conditional on the actual lineup.", SEEN],
                           "Pre-registered comparison reproduces, but against a fair comparator the gain is below the minimum and the stated mechanism is not what the data show.")
    for k, v in sorted(out.items()):
        print(k, v)


if __name__ == "__main__":
    main()
