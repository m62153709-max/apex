"""Write research/audits/BB-E19..E58 (Phase III basketball) JSON records and labs/audit/phase3_bb/family.json from the auditor's
own computed files. `uv run python -m labs.audit.phase3_bb.verdicts`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labs.audit.family import adjust
from labs.audit.stats import cluster_test
from labs.audit.phase3_bb.rescore import loss

H = Path("labs/audit/phase3_bb")
L = lambda n: json.loads((H / f"{n}.json").read_text())
ci = lambda r: f"{r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}]"
R = L("rescore")
seen = "Test seasons were already examined (Phase I/II); nothing here is clean evidence. Not Validated."
mm = ("Code review; own rescoring from saved predictions with own CRPS/log loss (labs/audit/phase3_bb/rescore.py); date- and game-clustered "
      "bootstrap; future-perturbation tests; independent baselines where stated. Lab module NOT rerun end to end (rescored from saved predictions).")


def extra_cmp(eid, a, b, by="date"):
    meta = json.loads(Path(f"research/experiments/{eid}.json").read_text())
    d = pd.read_parquet(f"artifacts/predictions/{eid}.parquet")
    d = d[d.split == "test"].reset_index(drop=True)
    diff = loss(meta, d, a) - loss(meta, d, b)
    day = pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d")
    return cluster_test(diff, day, n_boot=4000)


def c(eid, name):
    return R[eid]["cmp"][name]


def holm_family(ids, key="p"):
    p = [max(R[i]["cmp"][R[i]["baseline"]]["p"], R[i]["cmp"][R[i]["baseline"]]["p_game"]) for i in ids]
    return dict(zip(ids, adjust(p)[0])), dict(zip(ids, p))


def write(i, status, replicated, checks, issues, note):
    (Path("research/audits") / f"{i}.json").write_text(json.dumps(
        {"id": i, "status": status, "replicated": replicated, "method": mm, "checks": checks, "issues": issues, "note": note,
         "audited_at": "2026-12-15"}, indent=1))
    return status


def base_line(i):
    r = R[i]
    b = r["baseline"]
    x = r["cmp"][b]
    return (f"Own rescoring on test (n={r['n']}): primary '{r['primary']}' minus baseline '{b}' {ci(x)} (date-clustered; game-clustered "
            f"[{x['lo_game']:+.5f},{x['hi_game']:+.5f}]), p={x['p']:.2g}.")


def main():
    fam = {}
    for name, ids in {"minutes": ["BB-E19", "BB-E20", "BB-E21"], "perf": ["BB-E29", "BB-E30", "BB-E31", "BB-E32", "BB-E33"],
                      "lineup": ["BB-E40", "BB-E41", "BB-E42"],
                      "ncaam": ["BB-E49", "BB-E50", "BB-E51", "BB-E52", "BB-E53", "BB-E54", "BB-E55", "BB-E56", "BB-E58"]}.items():
        h, p = holm_family(ids)
        fam[name] = {i: {"p_conservative": p[i], "holm": h[i]} for i in ids}
    (H / "family.json").write_text(json.dumps(fam, indent=1))
    P = L("indep_play")
    lp = L("leak_minutes")
    lf = L("leak_perf")
    ll_ = L("leak_lineup")
    ln = L("leak_ncaam")
    ie = L("indep_elo")
    cal = L("calib")
    out = {}
    # ------------------------------------------------------------------ minutes
    d = pd.read_parquet("artifacts/predictions/BB-E19.parquet")
    d = d[d.split == "test"].merge(pd.read_parquet(H / "indep_play_preds.parquet").drop_duplicates("event_id"), on="event_id")
    y = d.y.to_numpy(float)
    f_ = lambda p: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    day = pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d")
    noeb = cluster_test(f_(d.p__hb_xgb.to_numpy(float)) - f_(d.p_noEB_auditor.to_numpy(float)), day, 4000)
    mixp = extra_cmp("BB-E20", "mix_full_p2p", "phase2_boost")
    leak_min = ("Future perturbation (minutes of all games from 2025-12-15 randomised): Kalman role state, workload and EB participation rates "
                f"for {lp['rows_checked']} earlier rows unchanged (max abs diff {max(lp['perturbed_kalman_workload_max_abs'].values()):.1e} / "
                f"{max(lp['eb_max_abs_diff_rows_up_to_first_tip'].values()):.1e}); cached features reproduced exactly. Phase II frame features were audited in Phase II.")
    iss_min = [seen, "Frozen spec hash covers final_run/play/minutes/mrun/data/features/frozen_cfg only; play_oof.py (which generated the participation predictions, with "
               "hyper-parameters passed on the command line), play_val.py (EB cache) and min_val.py (loader) are not hashed.",
               "Out-of-fold participation predictions for the test seasons (play_oof.parquet) were generated before the freeze time, although no metric was computed."]
    x = c("BB-E19", "phase2_xgb")
    out["BB-E19"] = write(
        "BB-E19", "Replicated", True,
        [base_line("BB-E19"), f"Against the deployed Phase II xgb: {ci(x)}; pre-registered minimum 0.005 met. Holm over the 3 minutes primaries: {fam['minutes']['BB-E19']['holm']:.2g}.",
         f"Auditor's boosted baseline WITHOUT the EB features (same Phase II + workload + Kalman features, grid of 3 configurations tuned on validation 2023-24, best {P['best_noEB']}): "
         f"hb_xgb minus it {ci(noeb)}; the author's own hb_noEB gives {ci(c('BB-E19', 'hb_noEB'))}. The empirical-Bayes hierarchy is worth about 0.002, below the 0.005 minimum.",
         "Out-status cap applied to Phase II xgb makes no difference (0 of 22,564 capped rows change the loss at 4 d.p.).",
         f"Calibration: ECE hb_xgb {cal['E19_hb_xgb_ece']:.4f}, Phase II xgb {cal['E19_phase2_xgb_ece']:.4f}, logit_absence {cal['E19_logit_absence_ece']:.4f}.", leak_min],
        iss_min + ["The pre-registration calls logit_absence 'the stronger of the two baselines'; it is far weaker (0.2819 vs 0.2176). The decision comparison is the Phase II xgb.",
                   "The gain is feature engineering (workload, Kalman role state, vacancy) inside a boosted learner, not hierarchical shrinkage; the noEB ablation was run at a different (700/6/0.03) configuration than hb_xgb (900/7/0.02), which does not change the picture (auditor grid)."],
        "Participation improvement over the deployed Phase II model reproduces and exceeds the minimum; most of it comes from new features, EB shrinkage adds ~0.002. Replicated on previously examined seasons only; not Validated.")
    x20 = c("BB-E20", "phase2_boost")
    out["BB-E20"] = write(
        "BB-E20", "Inconclusive", True,
        [base_line("BB-E20"), f"Against Phase II boosted minutes {ci(x20)}.",
         f"Holding Phase II's p_play fixed the mixture is worse than Phase II's boosted minutes: mix_full_p2p minus phase2_boost {ci(mixp)} (author: +0.041). The unconditional gain therefore comes from the participation model.",
         f"Calibration: mix_full is below its 0.5 level in {cal['E20_mix_full_below_level']['0.5']:.3f} of rows (point mass at 0 inflates lower quantile frequencies for all models alike).", leak_min],
        iss_min, "Gain over the tuned absence-aware baseline (about 1.2% of CRPS) is below the pre-registered 0.05; author status confirmed.")
    out["BB-E21"] = write(
        "BB-E21", "Inconclusive", True, [base_line("BB-E21"), f"Coverage below the 0.1/0.9 levels (mix_full): {cal['E21_mix_full_below_level']['0.1']:.3f}/{cal['E21_mix_full_below_level']['0.9']:.3f}.", leak_min],
        iss_min + ["No Phase II conditional-minutes comparator was stored, so the claim 'better than Phase II conditionally' cannot be checked."],
        "Below the pre-registered minimum; author status confirmed.")
    # ------------------------------------------------------------------ perf
    leak_perf = (f"Future perturbation (outcomes of all rows from 2025-12-15 randomised): Gamma-Poisson and Beta-Binomial filter states of {lf['rows_up_to_first']} earlier rows "
                 f"unchanged (max abs diff {max(lf['filter_max_abs_S1_S2_early_rows']):.1e}, {lf['bb_filter_max_abs_early_rows']:.1e}); usage ratio does not use outcomes. Hyper-parameter fits use training masks only (code review).")
    iss_perf = [seen, "Minutes and p_play are shared Phase II quantities, so gains are on the rate/dispersion side only.",
                "Simple baseline for 3PA chooses the fastest decay of the Phase II grid (0.9, a grid edge) in every fold; its tuning is weaker than reported ('tuned'). This would only shrink the 3PA gain further."]
    mins = {"BB-E29": 0.02, "BB-E30": 0.008, "BB-E31": 0.006, "BB-E32": 0.007, "BB-E33": 0.003}
    for i in mins:
        x = c(i, "simple")
        b2 = c(i, "p2boost")
        out[i] = write(i, "Inconclusive", True,
                       [base_line(i), f"Against Phase II boost {ci(b2)}. Pre-registered absolute minimum {mins[i]}: {'met' if -x['mean'] >= mins[i] else 'NOT met'}. "
                        f"Holm over the 5 perf primaries: {fam['perf'][i]['holm']:.2g} (significant but below the minimum).",
                        "Test PIT deciles within 0.012 of uniform for reb/ast/3PA/3PM; points tails slightly heavy-light (first/last decile 0.107/0.105).", leak_perf],
                       iss_perf, "Statistically detectable but below the pre-registered minimum effect; author status confirmed. "
                       + ("The points decomposition is the one real structural gain (about 0.77% of CRPS)." if i == "BB-E29" else ""))
    # ------------------------------------------------------------------ lineup
    leak_lu = (f"Future perturbation (stint points of all months from 2025-12 randomised, {ll_['n_late_obs_perturbed']} observations): ridge and box-prior RAPM paths for 2025-09..2025-12 unchanged "
               f"(max abs diff {ll_['ridge_max_abs']:.1e}, {ll_['bpm_max_abs']:.1e}). Kalman path changed by {ll_['kalman_max_abs_months_le_M0']:.2f} through the global pooled variance sigma2 (computed over all months incl. test); "
               f"with sigma2 held equal the difference is {ll_['kalman_max_abs_with_sigma2_held_equal']:.1e}.")
    iss_lu = [seen, "Kalman RAPM uses a pooled stint variance computed on all months, test included (small look-ahead; not a primary).",
              "WOWY baseline grids have the best variant at an edge (20 of {20,60,200}; 730 of {180,365,730}); more tuning of the baseline can only make the RAPM look worse.",
              "Stint reconstruction only enters ratings after the game completes (months strictly earlier), so within-game substitution order cannot leak into a forecast."]
    for i, mde in (("BB-E40", 0.003), ("BB-E41", 0.03), ("BB-E42", 0.03), ("BB-E39", 0.03)):
        ch = [base_line(i)]
        if i == "BB-E40":
            ch.append(f"Versus Phase II E17 primary {ci(c(i, 'wowy_injury_E17'))}; versus injury adjustment {ci(c(i, 'full_plus_injury'))}; roster-aware strength beats the injury adjustment (reproduced).")
        if i in ("BB-E40", "BB-E41", "BB-E42"):
            ch.append(f"Holm over the 3 lineup primaries (conservative of date/game p): {fam['lineup'][i]['holm']:.2g}.")
        ch.append(leak_lu)
        out[i] = write(i, "Inconclusive", True, ch, iss_lu, "No detectable gain over tuned WOWY (and the point estimate is worse for win and margin); author status confirmed. No prospective proposal needed.")
    x = c("BB-E46", "main")
    out["BB-E46"] = write("BB-E46", "Inconclusive", True,
                          [f"Own rescoring of the saved test rows (n={R['BB-E46']['n']}), lowrank minus main {ci(x)} (CRPS; the author's stint-level weighted MSE is +1.479 [+0.734,+2.229], worse).", leak_lu],
                          iss_lu + ["The stint-level weighted MSE cannot be recomputed from the saved game-level file; the interaction experiment itself was not rerun."],
                          "Pairwise lineup synergy unsupported (low-rank is not better; could be marked Rejected by the author). Author status confirmed.")
    # E43/E44 as ablations from saved E40/E41
    abl = {}
    for eid, kind in (("BB-E40", "win"), ("BB-E41", "margin")):
        abl[eid] = {"box_prior_minus_ridge": extra_cmp(eid, "bpm_net_inj", "ridge_net_inj"), "kalman_minus_ridge": extra_cmp(eid, "kalman_net_inj", "ridge_net_inj")}
    (H / "lineup_ablation.json").write_text(json.dumps(abl, indent=1))
    out["BB-E43"] = write("BB-E43", "Inconclusive", True,
                          [f"Not a saved experiment (ablation inside the E40/E41 meta). Recomputed from saved predictions: Kalman minus EW ridge win {ci(abl['BB-E40']['kalman_minus_ridge'])}, margin {ci(abl['BB-E41']['kalman_minus_ridge'])}.", leak_lu],
                          iss_lu, "Dynamics add nothing detectable at game level; reproduced.")
    out["BB-E44"] = write("BB-E44", "Inconclusive", True,
                          [f"Not a saved experiment. Recomputed: box-prior minus plain ridge win {ci(abl['BB-E40']['box_prior_minus_ridge'])}, margin {ci(abl['BB-E41']['box_prior_minus_ridge'])}.", leak_lu],
                          iss_lu, "The hierarchical box prior helps plain RAPM slightly (below minimum) but does not pass tuned WOWY; reproduced.")
    out["BB-E45"] = write("BB-E45", "Inconclusive", False,
                          ["Not rerun; not a saved experiment. The pre-defined roster-change flag is true for 2334 of 3013 test games (author's own admission), so the subset test is uninformative."],
                          [seen, "Subset definition is flawed; the pre-registered subset analysis is effectively untested."], "Inconclusive; not replicated.")
    # ------------------------------------------------------------------ ncaam
    leak_nc = (f"Future perturbation (final scores of all games from 2019-12-15 randomised): kf and tuned-Elo signals of earlier-dated games unchanged (max abs diff kf mu {ln['kf_max_abs_rows_dated_le_T0']['mu']:.1e}, "
               f"v {ln['kf_max_abs_rows_dated_le_T0']['v']:.1e}; Elo {ln['elo_max_abs_rows_dated_le_T0']['elo']:.1e}), including games on the first affected date; heads for 2020 unchanged when 2021+ outcomes are randomised ({ln['head_G0_2020_max_abs_p_diff']:.1e}).")
    iss_nc = [seen, "Phase I baselines were tuned on the seen seasons; filter and Elo hyper-parameters only on 2017-22.",
              "FROZEN_HASHES.json hashes the shared manifest data/manifests/ncaam.jsonl, which has changed since freezing (append-only shared file); run_holdout.py, evalkit.py, analysis.py and holdout_data.py are not in the hash."]
    nc_min = {"BB-E49": .002, "BB-E50": .002, "BB-E52": .002, "BB-E53": .002, "BB-E54": .002, "BB-E55": .002, "BB-E58": .002, "BB-E51": .05, "BB-E56": .05}
    for i, m in nc_min.items():
        ch = [base_line(i), f"Pre-registered minimum {m}: {'met' if -c(i, R[i]['baseline'])['mean'] >= m else 'NOT met'}. Holm over the 9 ncaam primaries: {fam['ncaam'][i]['holm']:.2g}."]
        iss = list(iss_nc)
        note = "Below the pre-registered minimum or interval covers zero; author status confirmed."
        status = "Inconclusive"
        if i == "BB-E50":
            x2 = c(i, "phase1_logit_full")
            ch += [f"Versus best APEX model (Phase I logit_full) {ci(x2)}: minimum not met. Per season: {x2['by_season']} (gain concentrated in 2026 and the partial 2027).",
                   f"Auditor re-tuned the Elo baseline with widened bounds (hca 0-150, f_n 0-1.5, k 5-120, ...; 85 trials, same objective, seed 777): validation objective {ie['val_obj']:.5f} vs author {ie['author_val_obj']:.5f} (no improvement; the author's Elo is at a local optimum); "
                   f"kf minus auditor Elo on test {ci(ie['kf_minus_audit_elo'])}.",
                   f"Calibration: ECE kf_G0 {L('calib_ncaam')['E50_kf_G0']['ece']:.4f}, Phase I logit {L('calib_ncaam')['E50_phase1_logit_full']['ece']:.4f}, tuned Elo {L('calib_ncaam')['E50_elo_tuned_G0']['ece']:.4f}.", leak_nc]
            iss += ["Phase I logit_full is itself a stronger model than elo_tuned (0.5292 vs 0.5356); calling elo_tuned the 'strongest simple model' flatters the filter. The decision comparison is the logit."]
            note = "Beats tuned Elo (and the auditor's re-tuned Elo) clearly, but not the best existing APEX model by the minimum; Inconclusive overall."
        elif i == "BB-E58":
            ch += [leak_nc]
            note = "Adding the filter margin to the Phase I features helps (-0.0014) but below the 0.002 minimum."
        out[i] = write(i, status, True, ch, iss, note)
    ho = c("BB-E57", "elo_tuned_G0")
    hp = c("BB-E57", "phase1_logit_full")
    cn = L("calib_ncaam")
    out["BB-E57"] = write(
        "BB-E57", "Replicated", True,
        [f"Own rescoring of the single-look out-of-era holdout (2008-10, n={R['BB-E57']['n']}): kf_G0 minus elo_tuned_G0 {ci(ho)}; minus Phase I logit refit in window {ci(hp)}. Log loss kf {R['BB-E57']['levels']['kf_G0']:.5f}, Elo {R['BB-E57']['levels']['elo_tuned_G0']:.5f}, logit {R['BB-E57']['levels']['phase1_logit_full']:.5f}.",
         "Direction holds in each of 2008, 2009 and 2010 against both baselines (by-season differences negative).",
         "Holdout data (ESPN-derived 2005-10) were fetched by APEX but referenced by no earlier loader, prereg or model code (holdout inventory grep); hyper-parameters in tune_kf.json/tune_elo.json are from 2017-22 files frozen before the look (hashes verified).",
         f"Calibration in the holdout is worse for kf (ECE {cn['E57_kf_G0']['ece']:.4f}) than tuned Elo ({cn['E57_elo_tuned_G0']['ece']:.4f}) and logit ({cn['E57_phase1_logit_full']['ece']:.4f}): home win rate runs about 2 points above kf's prediction in mid bins (era drift; the head is fit on only 2006-07).", leak_nc],
        ["Single look cannot be verified from file times alone (one saved file at 13:26:45); the code for the look (run_holdout.py) was written after the freeze and is not in the spec hash.",
         "The Phase I logit baseline is refit on only two seasons (2006-07, ~11k games) with a large feature set, so the margin over it (-0.0029) is inflated; the comparison with tuned Elo (same two-season head, same frozen-era hyper-parameters) is the fair one.",
         "Hyper-parameters come from a later era (backward-in-time robustness test, not validation); era drift (home advantage, neutral flags 6% vs 11%) is visible in the calibration.",
         "Fixed in the spec only for the replication of the kf-vs-tuned-Elo claim; the kf-vs-best-APEX claim remains Inconclusive on seen seasons."],
        "Replicated with caveats (out-of-era single look, level L1): the hierarchical filter beats tuned Elo by about 0.009 log loss out-of-era. It does not upgrade the Inconclusive verdict versus the best Phase I model. Not Validated.")
    # print summary
    for k, v in out.items():
        print(k, v)
    (H / "statuses.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
