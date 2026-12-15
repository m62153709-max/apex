"""Write research/audits/<ID>.json: auditor judgements (below) plus numbers from labs/audit/family.json.

Run `uv run python -m labs.audit.family` first, then `uv run python -m labs.audit.verdicts`.
"""
import json
from pathlib import Path

V, R, I, X, U = "Validated", "Replicated", "Inconclusive", "Rejected", "Under independent review"

RERUN = "Lab run_command rerun in an isolated copy of the repo: test/val predictions identical (max absolute difference 0)."
BBM = "Code review; full basketball pipeline rerun from raw; future-perturbation tests on ratings, schedule and availability features (no earlier row changed)."
NFM = "Code review; games/players rerun; future-perturbation test on team_features/Elo."
MLM = "Code review; full baseball pipeline rerun; future-perturbation tests on game features and plate-appearance rates."
ITM = "Code review; rerun; future-perturbation test on injury features and Elo."
TNM = "Code review; experiments/iid rerun from the lab's feature tables; lab leakage tests pass."

# id: (status, replicated, method, independent-result check, issues, note)
J = {
 "BB-E01": (R, True, BBM, "labs/audit/nba.py (own features, ESPN raw): context over own Elo -0.0067 [-0.0092,-0.0043]; over Elo+trailing home advantage -0.0061.",
   ["Lab primary does not survive Holm across 38 primary tests.", "Baseline is the raw Elo formula; gain is small."],
   "Effect reproduced; not Validated because the pre-registered comparison fails the family-wise correction."),
 "BB-E02": (V, True, BBM, "Own reimplementation: margin CRPS -0.088 [-0.115,-0.062]; -0.083 against Elo+trailing home advantage; better in all 5 seasons.",
   ["elo_linear baseline carries +0.7 pt home bias; the gain nevertheless persists against a drift-adaptive baseline.", "No injury input."], "Validated."),
 "BB-E03": (V, True, BBM, "labs/audit/others.py: own pace/efficiency features over rolling-10 totals -0.192 [-0.248,-0.135], all 5 seasons.",
   ["Baseline (team rolling-10) is simple."], "Validated for the stated baseline."),
 "BB-E04": (R, True, BBM, "Own reimplementation: points CRPS -0.082 [-0.089,-0.075] vs season average, all 5 seasons.",
   ["Population conditioned on the player appearing (minutes>0), which is not knowable pre-game."],
   "Robust conditional-on-appearance result; not a deployable pre-game forecast, so not Validated."),
 "BB-E05": (R, True, BBM, "Own reimplementation: minutes CRPS -0.283 [-0.298,-0.268] vs rolling-10, all 5 seasons.",
   ["Population conditioned on appearance; DNPs, the largest minutes risk, are excluded."],
   "Robust conditional result; not Validated because of the conditioning."),
 "BB-E06": (V, True, BBM, "Own reimplementation: context over own Elo -0.0056 [-0.0068,-0.0044], all 5 seasons.",
   ["Sparse roster information early season."], "Validated."),
 "BB-E07": (V, True, BBM, "Own reimplementation: margin CRPS -0.137 [-0.166,-0.111], all 5 seasons.", [], "Validated."),
 "BB-E08": (R, True, BBM, "labs/audit/nba.py: injury report over context -0.0057 [-0.0086,-0.0027] (60 min), -0.0047 (6 h), -0.0031 (24 h); shuffled-feature placebo +0.0000.",
   ["Injury archive compiled retrospectively: stamps cannot be proven to be publication times (plausibility passes: listed-Out played 0.2%, Questionable 53%).",
    "Lab Holm p=0.047 by date clusters, 0.066 by week clusters: borderline.", "Short 2020-21 initial training window.",
    "Partial 2027 season shows no gain in the independent version."],
   "Effect reproduced and larger in the reimplementation; archive caveat and borderline correction block Validated."),
 "NFL-E01": (V, True, NFM, "Own Elo vs home rate -0.056 [-0.072,-0.040], all 5 seasons.",
   ["Elo home-advantage optimum sits on the grid edge (25)."], "Validated (against a trivial baseline)."),
 "NFL-E02": (R, True, NFM, "Own Elo+record+QB+rest vs own Elo -0.0118 [-0.0197,-0.0037].",
   ["Fails Holm (p=0.11).", "Uses the listed (actual) starting QB and observed temperature/wind."],
   "Reproduced; does not survive family-wise correction."),
 "NFL-E03": (X, False, NFM, "No separate reimplementation; rerun confirms gbm is not better than logistic (+0.0048, 1 of 5 seasons better).",
   ["The prospective NFL ledger uses gbm (pre-registered lowest validation log loss) although it lost to logit_full on test. Ledger rows must stay; a new model_version should use logit_full or state that the component is Rejected."],
   "Rejection confirmed."),
 "NFL-E04": (R, True, NFM, "labs/audit/nfl.py: listed-starter QB value over Elo -0.0096 [-0.0160,-0.0032], all 5 seasons; previous-game starter only -0.0030 [-0.0073,+0.0014].",
   ["The gain depends on knowing this week's actual starter (schedule file field; equals first dropback passer in 99% of games).",
    "No timestamp shows when each starter was announced.", "Fails Holm (p=0.064)."],
   "Reproduced, but the value is essentially announced-starter knowledge."),
 "NFL-E05": (V, True, NFM, "Own features vs constant -0.72 [-0.88,-0.56], all 5 seasons; vs an Elo-linear baseline only -0.125 [-0.187,-0.064].",
   ["The pre-registered baseline (constant) is weak; over a rating baseline the gain is below the 0.20-pt threshold.", "Listed starter and observed weather used (not needed for the gain over constant)."],
   "Validated only for 'ratings/features beat a constant margin'."),
 "NFL-E06": (V, True, NFM, "Own features vs league average -0.23 [-0.34,-0.12]; lab no-weather variant still -0.225 [-0.315,-0.134].",
   ["Primary includes observed (not forecast) wind; about 20% of the gain depends on weather/roof."],
   "Validated: effect exceeds the threshold without weather."),
 "NFL-E07": (V, True, NFM, "Own Elo-linear mean plus prior-season key-number weights: -0.0203 [-0.0259,-0.0147], all 5 seasons.",
   ["Baseline is a smooth discretised Gaussian, so the gain reflects known score discreteness."], "Validated."),
 "NFL-E08": (R, True, NFM, "Own ridge vs roll8: -1.74 [-2.17,-1.32] yd, all 5 seasons.",
   ["Conditioned on the listed starter appearing.", "Population filter amended after the first test run (disclosed; the fix enlarged the effect)."],
   "Reproduced; conditioning and post-test amendment block Validated."),
 "NFL-E09": (R, True, NFM, "Own ridge vs roll8: -0.62 [-0.71,-0.52] yd, all 5 seasons.",
   ["Conditioned on the player recording a stat line (survivorship)."], "Reproduced conditional result."),
 "MLB-E01": (I, False, MLM, "labs/audit/mlb.py: starter over Elo+run differential -0.0011 [-0.0027,+0.0005]; second starter specification -0.0016 [-0.0033,+0.0000]; rotation average (no announcement) +0.0000.",
   ["Independent starter gain has the right sign but its CI includes 0 and is below the 0.002 threshold.",
    "Starter features use the pitcher who actually started (announced-starter assumption).",
    "Lab full model adds only -0.0006 [-0.0015,+0.0003] over its own two-variable Elo+starter model."],
   "Lab result survives Holm (p=0.034) but was not independently reproduced."),
 "MLB-E02": (V, True, MLM, "Own mean model, exact discrete CRPS: NegBin - Poisson -0.066 [-0.070,-0.061]; lab moments give -0.060 discrete (scorer's Gaussian approximation -0.047).",
   ["A distribution-shape result, not evidence of better game prediction; Poisson is a known mis-dispersed baseline.", "Scorer CRPS is a Gaussian approximation of a discrete skewed distribution."],
   "Validated (over-dispersion of team runs)."),
 "MLB-E03": (V, True, MLM, "Own mean model: NegBin - Poisson -0.0134 [-0.0165,-0.0103]; NegBin vs constant base rate only -0.0029 [-0.0058,+0.0001].",
   ["Poisson baseline scores no better than a coin flip (0.6931). The lab NegBin beats a constant rate by -0.0072; the simpler reimplementation does not clearly do so.", "Observed game-time weather and actual starter in both arms."],
   "Validated only as NegBin vs Poisson calibration; not as skill over the base rate."),
 "MLB-E04": (I, False, MLM, "Own logistic vs log5: -0.00045 [-0.00057,-0.00032].",
   ["Below the pre-registered 0.001 threshold."], "Author status Inconclusive confirmed."),
 "MLB-E05": (R, True, MLM, "Own logistic vs log5: -0.00038 [-0.00046,-0.00029], all 3 seasons.",
   ["Independent effect is below the 0.0005 threshold (lab -0.00059).", "Very small effect."],
   "Direction reproduced; practical size not secure."),
 "MLB-E06": (R, True, MLM, "labs/audit/others.py mlbhr: air density and wind over EV/LA/spray/park -0.00076 [-0.00103,-0.00051]; density alone -0.00033 (below threshold).",
   ["Conditional on contact: not a pre-game forecast.", "Observed game-time wind from the scorer.", "Validation block is one season."],
   "Reproduced physics effect; material caveats block Validated."),
 "MLB-E07": (I, False, MLM, "Rerun only.", ["Below the pre-registered 0.5 ft threshold."], "Author status Inconclusive confirmed."),
 "INT-E01": (I, True, ITM, "labs/audit/nfl.py: injury over Elo+rest -0.0066 [-0.0131,-0.0002]; over Elo+rest+point differential+starting QB -0.0031 [-0.0071,+0.0007]; over closing market -0.0003.",
   ["Fails Holm (p=0.15).", "Gain mostly from 2024; disappears against a QB-aware baseline.", "date_modified is a retrospective last-modified stamp.", "Validation CI included 0."],
   "Point estimate reproduced against the same weak baseline, but the claim is not secure."),
 "INT-E02": (I, False, ITM, "Own margin CRPS over Elo+rest -0.058 [-0.121,-0.001] (p=0.055); over QB-aware baseline -0.023 [-0.060,+0.011].",
   ["Fails Holm (p=0.19).", "Better in only 1 of 3 test seasons.", "Retrospective stamps."], "Not stable."),
 "INT-E03": (R, True, ITM, "labs/audit/nba.py: over Elo+back-to-back -0.0071 [-0.0102,-0.0040]; over richer context -0.0057; 24 h cutoff -0.0031.",
   ["About half of the lab's -0.0144 is due to a weak Elo baseline.", "Retrospectively compiled archive.", "Only two test seasons."],
   "Sign and significance reproduced; archive caveat blocks Validated."),
 "INT-E04": (R, True, ITM, "Own margin CRPS over Elo+back-to-back -0.098 [-0.128,-0.069]; over richer context -0.081; 24 h cutoff -0.038 (below threshold).",
   ["Magnitude depends on baseline and cutoff (lab -0.17).", "Retrospective archive.", "Two test seasons."],
   "Reproduced at smaller size."),
 "TEN-E01": (V, True, TNM, "labs/audit/tennis.py: lab logistic beats own stronger (margin-aware, validation-tuned, calibrated) Elo by -0.0175; beats Elo+rank+points by -0.0082 and +age by -0.0057 [-0.0079,-0.0034].",
   ["Pre-registered Elo baseline is weak: about 72% of the gain survives a stronger Elo and about 23% a stronger simple model.",
    "Single third-party compilation, non-commercial terms; tournament-start dates only."],
   "Validated for 'beats Elo'; quote -0.018 or smaller, not -0.024."),
 "TEN-E02": (R, True, TNM, "Own stronger Elo: -0.0103; Elo+rank+points+age: -0.0027 [-0.0048,-0.0006], under the 0.003 threshold.",
   ["About 55% of the gain survives a stronger Elo.", "WTA 2015 serve totals agree with the mirror in only 53% of matches (training data).",
    "Non-commercial data terms."],
   "Reproduced; a fair simple baseline nearly closes the gap."),
}
for k, extra in {"TEN-E03": "Markov not better than blended Elo.", "TEN-E04": "Markov not better than blended Elo.",
                 "TEN-E05": "Markov totals worse than lookup table.", "TEN-E06": "Markov totals worse than lookup table.",
                 "TEN-E07": "Markov deciding-set probability worse than base rate.",
                 "TEN-E08": "Markov deciding-set probability worse than base rate.",
                 "TEN-E09": "Momentum/pressure gain below the 0.0005 threshold.",
                 "TEN-E10": "No momentum/pressure gain."}.items():
    J[k] = (X, False, TNM, "Rerun and independent rescoring only.", [extra], "Rejection confirmed.")


def main():
    fam = json.loads(Path("labs/audit/family.json").read_text())
    assert set(J) == set(fam)
    out = Path("research/audits")
    out.mkdir(exist_ok=True)
    for i, (status, rep, method, indep, issues, note) in J.items():
        r = fam[i]
        checks = [RERUN,
                  f"Own rescoring: primary-baseline {r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}], p={r['p']:.2g}, "
                  f"Holm-adjusted p={r['p_holm']:.2g} (week-clustered {r['p_holm_week']:.2g}), BH q={r['q_bh']:.2g}, "
                  f"over 38 primary tests.",
                  f"Seasons better than baseline: {r['seasons_better']}/{r['seasons']}; pre-registered minimum "
                  f"{r['min_effect']} {'met' if r['meets_min'] else 'NOT met'}.", indep]
        if status == V:
            assert r["p_holm"] < .05 and r["meets_min"] and r["hi"] < 0, i
        (out / f"{i}.json").write_text(json.dumps({"id": i, "status": status, "replicated": rep, "method": method,
                                                   "checks": checks, "issues": issues, "note": note,
                                                   "audited_at": "2026-12-13"}, indent=1))
    import collections
    print(collections.Counter(v[0] for v in J.values()))


if __name__ == "__main__":
    main()
