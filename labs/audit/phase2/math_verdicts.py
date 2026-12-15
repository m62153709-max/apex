"""Write research/audits/MATH-*.json: auditor judgements (below) plus numbers from the phase2 audit outputs.

Run math_rerun_compare, math_family, math_ensemble, math_tennis, math_kalman, math_tails first.
"""
import collections
import json
from pathlib import Path

H = Path("labs/audit/phase2")
R, I, X = "Replicated", "Inconclusive", "Rejected"


def load(n):
    return json.loads((H / n).read_text())


def ci(c):
    return f"{c['mean']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}]"


def main():
    fam, rr = load("math_family.json"), load("math_rerun.json")
    en, tn, kl = load("math_ensemble.json"), load("math_tennis.json"), load("math_kalman.json")["lab_params"]
    recal = ("Code review: calibrator fitted on the source's validation rows only, scored on test; tennis fits are "
             "orientation-symmetric.")
    pool = "Code review: members chosen by the stated rule, joined on event_id, y/split checked, weights fitted on val only."
    state = "Code review: all games of a date predicted before any result of that date is absorbed; tuning stops at the last validation date."
    common_recal = ["Calibrator fitted on a block the source lab had already used for model selection; base models are refitted for test."]
    J = {}

    def add(i, status, replicated, method, independent, issues, note):
        J[i] = (status, replicated, method, independent, issues, note)

    for i in (2, 3, 4, 5, 7, 8, 9):
        add(i, X, False, recal, "Rerun and independent rescoring only.", common_recal,
            "Rejection confirmed: recalibration does not reach the 0.002 threshold.")
    J["MATH-E08"] = None
    add(1, I, False, recal, "Rerun and independent rescoring only.", common_recal, "Author status Inconclusive confirmed.")
    add(6, X, False, recal, "Rerun and independent rescoring only.",
        common_recal + ["CI excludes 0 but the gain (-0.0008) is below 0.002 and fails Holm."],
        "Rejection confirmed under the pre-registered minimum effect.")
    J["MATH-E08"] = (X, False, recal, "Rerun and independent rescoring only.",
                     common_recal + ["Recalibration made the source model worse (+0.0117); fails Holm over 24 (p=0.15)."],
                     "Rejection confirmed.")
    add(10, I, False, pool, "Rerun and independent rescoring only.", ["CI includes 0."], "Author status confirmed.")
    for i in (11, 12, 13):
        add(i, X, False, pool, "Rerun and independent rescoring only.", ["No gain over the lab primary."], "Rejection confirmed.")
    for i, t in ((14, "atp"), (15, "wta")):
        e = en[t]
        extra = (["Against the Platt-recalibrated primary the ATP gain is " + ci(e["pool_vs_recalibrated_primary"]) +
                  " (CI includes 0): about half of it is calibration."] if t == "atp" else
                 ["The gain survives recalibrating the primary, but is small."])
        add(i, I, True, pool,
            f"labs/audit/phase2/math_ensemble.py (own optimiser): pool vs primary {ci(e['pool_vs_primary'])}, max probability "
            f"difference from the lab {e['max_abs_diff_vs_lab_pool']:.1e}; walk-forward weights {ci(e['walk_forward_pool_vs_primary'])}; "
            f"equal weights {ci(e['equal_weight_pool_vs_primary'])}.",
            ["Below the pre-registered 0.002 threshold.", "Fails Holm over the 24 MATH and over all 62 primary tests.",
             "Weights learned on train-only member fits are applied to members refitted on train+validation."] + extra,
            "Point estimate reproduced; too small for the pre-registered claim.")
    add(16, X, False, state, "Rerun only.", ["No gain over Elo."], "Rejection confirmed.")
    add(17, X, False, state, "Rerun only.", ["Kalman margin mean tuned on win log loss is over-dispersed; CRPS worse than Elo-linear."],
        "Rejection confirmed.")
    w18, m19 = kl["win"], kl["margin"]
    own = ("labs/audit/phase2/math_kalman.py (own filter, raw ESPN release files, 5 late games absent, own tuning reaches "
           "the same validation loss 0.62947; randomising later margins leaves earlier predictions unchanged). ")
    add(18, I, True, state, own + f"vs lab Elo {ci(w18['vs_lab_elo'])}; vs Elo+trailing home margin {ci(w18['vs_elo_plus_trailing_hfa'])}.",
        ["CI includes 0; below the 0.002 threshold."], "Author status Inconclusive confirmed.")
    add(19, I, True, state, own + f"CRPS vs elo_linear {ci(m19['vs_elo_linear'])}; vs Elo+trailing home margin "
        f"{ci(m19['vs_elo_plus_trailing_hfa'])}; vs Elo fitted on the last two seasons {ci(m19['vs_elo_2season_window'])}.",
        ["Below the pre-registered 0.05-point threshold.",
         "About three quarters of the gain disappears when the Elo baseline is given a trailing home-margin input "
         "(elo_linear carries a stale home-advantage bias); the remainder is not distinguishable from 0.",
         "Worse than elo_linear in 2023.", "Kalman CRPS (7.86) is also worse than the lab's validated BB-E02 ridge_full."],
        "Passes Holm, but it is mostly a baseline defect and misses the minimum effect.")
    add(20, X, False, state, "Rerun only.", ["No CRPS gain."], "Rejection confirmed.")
    add(21, X, False, state, "Rerun only.", ["No CRPS gain (very slightly worse)."], "Rejection confirmed.")
    for i, t in ((22, "atp"), (23, "wta")):
        e = tn[t]
        add(i, R, True, "Code review: tau chosen on validation log loss, same events, no lab test value used in fitting.",
            f"labs/audit/phase2/math_tennis.py (own vectorised Markov chain; lab serve-point inputs): own tau {e['tau']}, uncertain vs "
            f"point {ci(e['uncertain_vs_point'])}; vs val-fitted Platt map of the point model {ci(e['uncertain_vs_platt'])}; "
            f"vs val-fitted serve-gap shrinkage {ci(e['uncertain_vs_gap_shrink'])}. Total games (not pre-registered as primary): "
            f"log score vs empirical lookup table {ci(e['games_logscore_uncertain_vs_lookup'])}, vs best gap-shrinkage "
            f"{ci(e['games_logscore_uncertain_vs_shrink_games'])}.",
            ["The pre-registered baseline is the uncalibrated simulator. For match winner the uncertainty term is no better "
             "than one-parameter recalibration (Platt, gap shrinkage, or the lab's markov_recal): it is shrinkage.",
             "Metadata calls lab_markov_recal 'val-recalibrated'; labs/tennis/experiments.py fits it on all pre-split seasons.",
             "Serve-point inputs are the tennis lab's (hyperparameters chosen on validation); test seasons were already seen.",
             "The total-games gain is a secondary, descriptive result; it needs its own pre-registered test."],
            "Replicated as stated (uncertainty beats the raw simulator). Not Validated: the baseline is not strong.")
    add(24, X, False, "Code review: tau chosen on validation log score.", "Rerun: validation selects tau=0.",
        ["The primary is numerically identical to the baseline, so the test comparison is vacuous; the evidence is the "
         "validation curve (no tau>0 helps)."], "Rejection confirmed (on validation).")

    out = Path("research/audits")
    for n in range(1, 25):
        eid = f"MATH-E{n:02d}"
        status, rep, method, indep, issues, note = J.get(eid) or J[n]
        r, x = fam[eid], rr[eid]
        assert x["status_same"] and x["same_rows_and_columns"]
        assert r["rule_status"] == r["author_status"], eid
        checks = [f"Lab modules rerun in an isolated copy: predictions max absolute difference {x['max_abs_diff']:.1e}, status unchanged.",
                  f"Own rescoring: primary-baseline {r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}], p={r['p']:.2g}; Holm over 24 MATH "
                  f"p={r['p_holm_math24']:.2g}, over all 62 primary tests p={r['p_holm_all62']:.2g} (week-clustered "
                  f"{r['p_holm_week_all62']:.2g}), BH q(62)={r['q_bh_all62']:.2g}.",
                  f"Pre-registered decision rule reapplied: {r['rule_status']} (matches author). Seasons better "
                  f"{r['seasons_better']}/{r['seasons']}; minimum {r['min_effect']} {'met' if r['meets_min'] else 'NOT met'}.",
                  indep]
        (out / f"{eid}.json").write_text(json.dumps({"id": eid, "status": status, "replicated": rep, "method": method,
                                                     "checks": checks, "issues": issues, "note": note,
                                                     "audited_at": "2026-12-14"}, indent=1))
    print(collections.Counter(json.loads((out / f"MATH-E{n:02d}.json").read_text())["status"] for n in range(1, 25)))


if __name__ == "__main__":
    main()
