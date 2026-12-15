"""Write research/audits/<ID>.json for the Phase III NFL / MLB / tennis audit. Numbers are read from rescore.json, holm.json,
nfl_team_audit.json, nfl_strong_baseline.json, ten_baseline_*.json, mlb_*.json, ten_leak.json.   uv run python -m labs.audit.phase3.verdicts_p3
Rule (as Phase II): Replicated = pre-registered comparison reproduced from saved predictions with own scoring, widest-cluster CI
below zero, point effect at or beyond the pre-registered minimum, Holm (per sport family) satisfied, no leakage found, survives the
auditor's stronger comparator where one exists. Never Validated: every retrospective test season was seen."""
import json
from apex import ROOT
H = ROOT / "labs" / "audit" / "phase3"
R = json.loads((H / "rescore.json").read_text())
HO = json.loads((H / "holm.json").read_text())
TB = json.loads((H / "nfl_team_audit.json").read_text())
SB = json.loads((H / "nfl_strong_baseline.json").read_text())
TA, TW = (json.loads((H / f"ten_baseline_{t}.json").read_text()) for t in ("atp", "wta"))
MB = json.loads((H / "mlb_baseline.json").read_text())
SEEN = "Test seasons were already seen in Phase I/II; no fresh holdout, so nothing here can be Validated."


def ci(v, k="day"):
    return f"{v[k]['mean']:+.5f} [{v[k]['lo']:+.5f},{v[k]['hi']:+.5f}]"


def line(i):
    r = R[i]; v = r["vs_baseline"][r["primary"]]
    cl = ", ".join(f"{k} {v[k]['lo']:+.5f}..{v[k]['hi']:+.5f}" for k in v if isinstance(v[k], dict) and "lo" in v[k])
    s = ", ".join(f"{k} {x:+.5f}" for k, x in v["by_season"].items())
    return [f"Own rescoring (own scorer, corrected quantile-level weights where quantile), n={r['n']}: {r['primary']} minus {r['baseline']} {ci(v)} (day-clustered); CIs by cluster: {cl}; widest [{v['ci_wide'][0]:+.5f},{v['ci_wide'][1]:+.5f}].",
            "By season: " + s + "."]


def holm_txt(i):
    for g, d in HO.items():
        if i in d:
            return f"Holm within {g} (widest-cluster p {d[i][0]}): adjusted {d[i][1]}."
    return ""


def write(i, status, replicated, method, extra, issues, note):
    chk = line(i) + ([holm_txt(i)] if holm_txt(i) else []) + extra
    (ROOT / "research" / "audits" / f"{i}.json").write_text(json.dumps(
        {"id": i, "status": status, "replicated": replicated, "method": method, "checks": chk, "issues": issues, "note": note,
         "audited_at": "2026-12-15"}, indent=1))
    return status


NFLW = ("Code review; independent rescoring from saved predictions (own scorer with corrected quantile-level weights; day/week/game/player clusters); "
        "independent strong baseline (nfl_strong_baseline.py: lab's frozen tuned mean x walk-forward Poisson context adjustment); lab's own leak test read, "
        "pre-registration order from file times. The 5-season structural simulation (about 1.5 min/season) and the 421-evaluation baseline tuning were not rerun.")
NFLT = ("Code review; independent rescoring from saved predictions (season-week/day/game clusters); filter future-perturbation test (nfl_team_audit.py, "
        "re-runs the Kalman filter, about 2 s per pass); E36 key-number reweight re-estimated out of sample with own fits. Type-II ML fits and the Elo search were not rerun.")
MLBM = ("Code review; independent rescoring from saved predictions; pytest of tests/test_mlb_suspended.py (3 pass); suspended-gid check of saved predictions; "
        "Phase II vs corrected prediction comparison; MLB-E25 filter future-perturbation test (mlb_dyn_leak.py, filter re-run); log5 recalibration baseline. "
        "The Phase II pipelines on corrected tables (E20-E24) and the MLB-E25 fixed-effect fits were not rerun.")
TENM = ("Code review; independent rescoring from saved predictions (day/week/tournament clusters); future-perturbation test of the Elo and dynamic filters (ten_leak.py); "
        "independent re-tuning of the Elo baseline (continued search from the lab optimum plus a perturbed restart, 200 evaluations each, ten_baseline.py); "
        "FROZEN hashes recomputed. The 220-evaluation filter searches and the stack/totals/sets validation grids were not rerun.")
fl, ml = TB["filter_leak"], json.loads((H / "mlb_dyn_leak.json").read_text())


def main():
    out = {}
    nflw_issues = ["Phase III workload has no FROZEN.md hash listing (PROTOCOL_HOLDOUT section 1); acceptable only because no prospective proposal is made.",
                   "Structural simulator uses game-context team-volume inputs (pre-game Elo margin, points for/against, weather, QB change/out) that the tuned baseline does not; where it loses anyway this is moot, where it wins (pass attempts) the information advantage is a confounder.", SEEN]
    ctx = lambda s: (f"Own strong baseline (lab tuned mean x Poisson context adjustment, walk-forward): tuned_plus_context {SB[s]['means']['tuned_plus_context']:.4f} vs tuned {SB[s]['means']['tuned_recomputed']:.4f} "
                     f"(adjustment {SB[s]['tuned_plus_context_minus_tuned']['mean']:+.4f}); structural minus it {SB[s]['structural_minus_tuned_plus_context']['mean']:+.4f} [{SB[s]['structural_minus_tuned_plus_context']['lo']:+.4f},{SB[s]['structural_minus_tuned_plus_context']['hi']:+.4f}]. "
                     f"Recomputed tuned predictions equal the saved ones (max abs diff {SB[s]['tuned_recomputed_matches_saved_maxabs']:.1e}).")
    out["NFL-E22"] = write("NFL-E22", "Inconclusive", True, NFLW,
        ["Tuned baseline minus Phase II baseline reproduced; gain 0.0026 of 0.373 (0.7%) is below the pre-registered 1% (-0.0037). Phase II primaries stay ahead of tuned (tuned minus p2prim +0.0032).",
         "n_variants_tried 428 verified: seven baseline tunings evaluated 43+53+73+53+73+53+73 = 421 configurations (baseline_config.json), plus 2 structural validation configs and 5 test ablations.",
         "Prereg 08:25; baseline_config.json 02:55 (validation only); frozen test simulations 08:40-08:46: order consistent."],
        ["Some tuned parameters still on grid edges (k lowest for rush/pass yards, rate half-life 24 largest), which can only favour the structural model's comparison slightly; none changes a verdict.", *nflw_issues],
        "Retune of the Phase II baseline helps by 0.7%, confirming that Phase II baselines were weak; below the 1% minimum, hence Inconclusive.")
    for i, s, st, nt in (("NFL-E23", "targets", "Inconclusive", "Gain -0.0056 not significant and below 1% minimum; Phase II primary is better than structural."),
                         ("NFL-E24", "rec", "Rejected", "Structural no better than tuned; Phase II primary better."),
                         ("NFL-E25", "rec_yds", "Rejected", "Structural no better than tuned; Phase II primary better by 0.13."),
                         ("NFL-E26", "carries", "Rejected", "Structural worse than tuned (+1.0%)."),
                         ("NFL-E27", "rush_yds", "Rejected", "Structural worse than tuned (+0.7%); the widest-cluster CI includes zero but the point estimate has the wrong sign."),
                         ("NFL-E29", "pass_yds", "Rejected", "No difference from tuned; Phase II primary better by 0.93.")):
        out[i] = write(i, st, True, NFLW, [ctx(s), "Ablation attribution (E23 ablation columns) was not re-derived; ablations were applied at simulation time with fits unchanged and the lab's own narrative (availability and limited-role regime carry the gains) is a description, not a test."],
                       nflw_issues, nt)
    out["NFL-E28"] = write("NFL-E28", "Inconclusive", True, NFLW,
        [ctx("pass_att"), "Stronger comparator: Phase II primary (NFL-E18 blend) remains better than structural: p2prim minus tuned -0.0760 vs structural minus tuned -0.0654, so structural minus p2prim is about +0.023 (worse).",
         "The lab reports Holm p=0.028 using date clusters; with the widest cluster (player, p=0.01) Holm over the seven conditional primaries is 0.07, i.e. not significant at 0.05. Point effect -1.36% passes the 1% minimum.",
         "Gain is stable by season (all five negative)."],
        ["Author status Preliminary downgraded: not robust to the widest-cluster Holm test, and not better than the best APEX model for this target.",
         "The structural volume model sees game-script covariates (Elo margin, points, weather, QB change) that the tuned baseline lacks; a naive Poisson context adjustment of the tuned mean made things worse (4.976 vs 4.804), so the information explanation is not demonstrated either way.", *nflw_issues],
        "Reproduced (-0.065), but it is the only structural gain, it is behind Phase II qgb/mc, and it does not clear Holm with the widest cluster.")
    out["NFL-E30"] = write("NFL-E30", "Inconclusive", True, NFLW, ["Stacked standardised unconditional mixture; difference -0.00006, indistinguishable from zero (minimum -0.0030)."], nflw_issues, "Author status confirmed.")
    out["NFL-E31"] = write("NFL-E31", "Inconclusive", True, NFLW,
        ["Joint exceedance log loss structural minus independent reproduced (-0.0677). Pairs are selected conditionally on both players playing, in simulation and data alike; no leakage found.",
         "The comparator is a trivial strawman: two of three pair types (receptions vs receiving yards of the same player; carries vs rush yards) are mechanically dependent, so independence cannot be competitive. The Phase II copula (NFL-E21) was not compared."],
        ["Author status Preliminary downgraded: the claim 'positive dependence' is established, but there is no evidence of an advantage over a simple copula or a per-pair-type correlation.", *nflw_issues],
        "Narrow, true but uninformative (the same caveat as Phase II NFL-E21).")
    leak = [f"Filter future-perturbation test: scores of all {fl['n_late_perturbed']} games in 2022+ permuted and shifted, filter re-run with the frozen 2017 parameters; max abs change of mean/variance margin and total for the {fl['n_early']} earlier games = 0.0 (power: later games change by up to {fl['max_abs_change_late_(power)']['mm']:.1f} points).",
            "Prediction is made before the state update in ssm.run (code read)."]
    tissues = ["NFL-E32..E39 have no FROZEN.md hash listing; the 2003-05 out-of-era look was labelled 'frozen spec' in the prereg but PROTOCOL_HOLDOUT section 1 (hash via apex.freeze) was not followed.",
               "Oracle starting QB (the actual starter) in all headline tables; E34 shows this flatters backtests by about 0.004.", "n_variants_tried 32 counts only validation scores viewed (12 + env grids); the 654-evaluation Elo search and the type-II ML fits were on 2006-2017 training data, not validation.", SEEN]
    out["NFL-E32"] = write("NFL-E32", "Inconclusive", True, NFLT, leak + ["Independent Elo tuning not repeated; the lab's Elo_wide used a wide search on 2008-2017 with edge parameters reported."], tissues, "Author status confirmed (-0.0016, CI includes zero).")
    out["NFL-E33"] = write("NFL-E33", "Rejected", True, NFLT, leak + ["State space is worse than tuned QB-Elo (+0.0059); ablation without QB state worse than full (+0.0051 [+0.0007,+0.0095], lab)."], tissues, "Author rejection confirmed.")
    out["NFL-E34"] = write("NFL-E34", "Rejected", True, NFLT, leak, tissues, "Author rejection confirmed.")
    out["NFL-E35"] = write("NFL-E35", "Rejected", True, NFLT, leak + ["The state space has no rest/weather/EPA-ridge features, so this compares an unfeatured filter with a featured ridge."], tissues, "Author rejection confirmed: significantly worse than the Phase II ridge in margin CRPS.")
    e = TB["E36_rescore"]
    k = e["test_key_minus_gauss_ls"]
    out["NFL-E36"] = write("NFL-E36", "Rejected", True, NFLT,
        leak + [f"Pre-registered primary (compound-score discrete vs Gaussian, exact margin log score): rejected, {e['test_disc_minus_gauss_ls']['mean']:+.4f} [{e['test_disc_minus_gauss_ls']['lo']:+.4f},{e['test_disc_minus_gauss_ls']['hi']:+.4f}].",
                f"Key-number reweighting (NOT a pre-registered primary; secondary): test log score key minus Gaussian {k['mean']:+.4f} [{k['lo']:+.4f},{k['hi']:+.4f}] reproduced from saved pmfs; validation {e['val_key_minus_gauss_ls']['mean']:+.4f}; per test season " + ", ".join(f"{a} {b:+.3f}" for a, b in e['key_minus_gauss_by_test_season'].items()) + ".",
                "Data used for the reweight (code read, final.py/evalcore.keynumber_reweight): empirical/predicted ratio per integer margin, fitted on the filter's walk-forward Gaussian pmfs and outcomes of seasons 2008-2017 only, then applied to 2022-26 Gaussian pmfs: a legitimate out-of-sample recalibration, no test data in the fit, 57 free ratios.",
                f"Own refits: ratio fitted on validation 2018-21 only (a different fit set) {e['own_reweight_fit_on_val_only_test_minus_gauss']['mean']:+.4f} [{e['own_reweight_fit_on_val_only_test_minus_gauss']['lo']:+.4f},{e['own_reweight_fit_on_val_only_test_minus_gauss']['hi']:+.4f}]; symmetric (+m and -m pooled) {e['own_symmetric_reweight_val_only_test_minus_gauss']['mean']:+.4f}; fitting on the test itself (in-sample bound) {e['INSAMPLE_fit_on_test_itself_minus_gauss']['mean']:+.4f}, so overfit inflation of the lab number is small.",
                f"Mechanism: observed P(|m|=3)={e['P(|m|=3) obs/gauss/key'][0]:.3f} vs Gaussian {e['P(|m|=3) obs/gauss/key'][1]:.3f}, P(|m|=7) {e['P(|m|=7) obs/gauss/key'][0]:.3f} vs {e['P(|m|=7) obs/gauss/key'][1]:.3f}; raw 2006-17 margin frequencies 0.145 (3), 0.092 (7). Key margins (39% of games) gain {e['key_minus_gauss_ls_on_key_margins_test']:+.3f} nats, non-key margins lose {e['key_minus_gauss_ls_on_nonkey_margins_test']:+.3f}. CRPS improves by {e['crps_key_minus_gauss_test']:+.4f}; win probabilities move by {e['pwin_mean_abs_change']:.4f} on average, so win log loss is unaffected."],
        tissues + ["The gain is large only because the comparator is a smooth Gaussian that ignores the well-known NFL score lattice; it is a marginal-frequency recalibration (one global ratio vector, not game-specific), not a model insight. It was not pre-registered and was viewed on validation, so it is exploratory despite the clean fit window.", "Lattice position assumes the margin mean is well centred; the reweight is not conditional on game total or mean."],
        "Primary rejected as the author says. Secondary: the key-number recalibration is real and out-of-sample (Replicated as a descriptive/exploratory finding), worth about 0.10-0.13 nats of exact-margin log score; it does not change win probabilities.")
    out["NFL-E37"] = write("NFL-E37", "Inconclusive", True, NFLT, leak + ["Misses the -0.05 minimum by 0.0001 (point -0.0499); widest-cluster CI [-0.095,-0.004]; Holm over four team primaries 0.093; observed, not forecast, weather."], tissues, "Author status confirmed.")
    out["NFL-E39"] = write("NFL-E39", "Inconclusive", True, NFLT, leak, tissues, "Author status confirmed.")

    mi = ["No FROZEN.md hash listing for MLB-E25 (PROTOCOL_HOLDOUT section 1); the 1990-99 holdout cannot test a PA model, so no L1 look exists.", "Test seasons 2024-26 seen in Phase I/II.", "Hyperparameter tuning grids hit lower edges twice and were extended (lab statement; 64 filter configurations + 10 variants = 74 recorded)."]
    rerun_chk = ["Phase II vs corrected predictions on common test events (mlb_compare.json): all rows' probabilities differ slightly (models are refitted on the shortened tables; mean abs change 1e-4..1e-3, 0.017 for the Monte-Carlo simulation pmf), no test event of any suspended gid remains in any E20-E25 file (36 suspended gids, 0 rows).",
                 "tests/test_mlb_suspended.py: 3 passed in 12 s (corrected tables contain no suspended gid; scrambling every outcome with true date after the cut leaves earlier workload/participation features byte-identical; the uncorrected pipeline does change, so the test has power)."]
    for i, p2 in (("MLB-E20", "E08"), ("MLB-E21", "E15"), ("MLB-E24", "E17")):
        out[i] = write(i, "Replicated", True, MLBM, rerun_chk + [f"Corrected-table delta matches the Phase II value for {p2} to within 0.0004 (Phase II audit status Replicated)."],
                       mi[1:2] + (["Matchup is known at the start of the PA: not a pre-game forecast; gain over tuned log5 is 0.16% of the log score."] if i == "MLB-E21" else []) + (["Headline gain mostly the batters-faced model plus lineup (Phase II decomposition); the PA model itself is not significantly better than tuned log5 on the same lineup."] if i == "MLB-E20" else []),
                       "Phase II result reproduces on the corrected tables; the suspended-game defect does not matter for these results.")
    out["MLB-E22"] = write("MLB-E22", "Inconclusive", True, MLBM, rerun_chk + ["Phase II audit status Inconclusive; 2025 alone -0.00077 is below the -0.001 minimum; elo features (Phase I) already exclude suspended games and are identical in both runs."], mi[1:2], "Same finding as Phase II: statistically nonzero, fragile by season, not independent of Phase I.")
    out["MLB-E23"] = write("MLB-E23", "Inconclusive", True, MLBM, rerun_chk + ["Against the fair comparator (independent slots with a shared effect): simulation minus independent_shared_effect = -0.0070 (1.8551 vs 1.8621); the effect-free simulation scores 1.8558, so the shared-effect mechanism is not what drives the gain; the pre-registered baseline is weak (Phase II finding unchanged)."], mi[1:2], "Reproduces against the weak baseline (-0.0291) but not against the fair one (-0.0070, minimum -0.01).")
    d = R["MLB-E25"]["vs_baseline"]
    out["MLB-E25"] = write("MLB-E25", "Inconclusive", True, MLBM,
        ["dyn_full minus log5 -0.00246 (minimum -0.005 not reached); dyn_full minus multinom -0.00020 [-0.00045,+0.00002] (minimum -0.0035). multinom itself is -0.00225 vs log5.",
         f"Filter future-perturbation test (mlb_dyn_leak.py): after scrambling {ml['n_perturbed']} PA outcomes after day {ml['cut_day']}, league offsets, batter, pitcher abilities and variances for the {ml['n_pre']} earlier PAs change by 0.0 (power: later rows change by up to {ml['max_change_late_(power)']['Ab']:.2f} logits). league_logit uses strictly earlier days; day-batched updates; Statcast as-of uses strictly earlier days (asof allow_exact_matches=False).",
         f"Own baseline strengthening (log5 recalibrated on validation with 8 parameters): test {MB['test_means']['log5_recal_on_val']:.4f} vs log5 {MB['test_means']['log5']:.4f} (gain {MB['recal_minus_log5'][0]:+.5f}), so log5 is not weak; dyn_full minus recalibrated log5 {MB['dyn_minus_recal'][0]:+.5f}.",
         "Drift (static filter) adds nothing: static minus dyn -0.00002; the 'dynamic' claim is not supported. Statcast is the only large component (no_statcast +0.0017).",
         "Ordering: prereg and freeze note 13:16; hp.json 12:36; P_*.npy (which include test rows, scored only in eval_e25.py per its docstring and the run log) 12:41-13:16; e25_results.json 13:16:55. The prereg file time is later than the primary test-row prediction file, so 'written before any test look' rests on the code only scoring validation in the fit stage."],
        mi + ["Per-PA log score with the matchup known: not a pre-game forecast.", "Physics carry index lost to park-factor dummies (lab ablation; not re-derived)."],
        "Author status confirmed: -0.0025 vs log5 is below the -0.005 minimum and the model is indistinguishable from the Phase II multinomial.")

    def t(i, status, rep, note, extra=(), issues=()):
        tt = TA if i.endswith(("17", "19", "21", "23", "25")) else TW
        out[i] = write(i, status, rep, TENM, [f"Filter future-perturbation test (ten_leak.json): winners/losers, ranks, ages, scores flipped/permuted for all 2024+ matches; Elo and dynamic filter outputs for pre-cut matches change by 0.0 on both tours.", *extra],
                       ["FROZEN hash check: 14 of 15 files in FROZEN.md recompute to the listed SHA-256; research/hypotheses/phase3_tennis.json was edited after freezing (code, configs, ratings and the prereg are unchanged).",
                        "n_variants_tried differs between report (about 720 per tour) and the experiment JSONs (480/481).", "Ablations (TEN-H24) were not run; dynamic components are untested.", "ATP eta (volatility) at its bound with the wrong sign: volatility structure inactive.", SEEN, *issues], note)
    t("TEN-E17", "Rejected", True, "Author status confirmed (borderline: lower CI bound -0.0020 equals the minimum).", [])
    t("TEN-E18", "Rejected", True, "Author status confirmed.", [])
    for i, tt in (("TEN-E19", TA), ("TEN-E20", TW)):
        t(i, "Inconclusive", True, "Author Preliminary downgraded: effect reproduces and exceeds the 0.002 minimum, but the unadjusted p (0.02-0.03) does not survive Holm over the ten pre-registered primaries; the stand-alone result is nevertheless supported by E25 on ATP and by the in-window tuning gain.",
          [f"Independent baseline re-tune (200 further evaluations from the lab optimum and from a perturbed start, same window 2014-2023): Elo tuning loss {tt['lab_elo']['tune']:.5f} -> {tt['continue']['tune']:.5f} / {tt['jitter']['tune']:.5f}; test log loss {tt['lab_elo']['test']:.4f} -> {tt['continue']['test']:.4f} / {tt['jitter']['test']:.4f}; dynamic filter {tt['lab_dyn']['test']:.4f}. The Elo baseline is not under-tuned; the lab's test numbers reproduce exactly (0.6213/0.6175 ATP, 0.6130/0.6095 WTA).",
           "The dynamic filter has 16 tuned hyper-parameters against 9 for Elo (same 220-evaluation budget), a capacity difference; the tuning-window gain (0.0046 ATP, 0.0039 WTA) is similar to the test gain, i.e. no sign of overfitting."],
          ["Stand-alone only: no gain inside the stack (E17/E18)."])
    t("TEN-E21", "Rejected", True, "Author status confirmed (gain 0.003 vs minimum 0.03).")
    t("TEN-E22", "Rejected", True, "Author status confirmed: significant (Holm 0.01) but 0.004 CRPS is 8x below the 0.03 minimum.")
    t("TEN-E23", "Rejected", True, "Author status confirmed.")
    t("TEN-E24", "Rejected", True, "Author status confirmed: significant but 0.0017 is a third of the 0.005 minimum.")
    t("TEN-E25", "Replicated", True, "Reproduced out of era: single frozen look, hyper-parameters from 2014-2023 tuning, effect 0.0046 (minimum 0.002), widest CI excludes zero, Holm over ten 0.01, positive in all four seasons. Not Validated (a retrospective transfer test).",
      ["Ordering: ratings tuned 13:17/13:41, config 13:43, prereg 13:50:04, FROZEN 13:50:10, E25/E26 saved 14:00:05/14:00:08; old.py hash matches FROZEN.md; one save per experiment (a dry run cannot be excluded without version control).", "Same Elo baseline whose tuning was independently confirmed (see E19)."],
      ["Coefficients of the stack fitted 2005-2023 (backwards in time); data are an unofficial mirror; stand-alone metric only; 1996 first-season ratings have 5 years of warm-up only."])
    t("TEN-E26", "Inconclusive", True, "Author status confirmed: WTA stand-alone gain absent in 1996-99 (-0.0001), so the ATP result is not uniform across tours and eras.", [])
    json.dump(out, open(H / "verdicts_p3.json", "w"), indent=1)
    from collections import Counter
    print(Counter(out.values()))


if __name__ == "__main__":
    main()
