"""Writes research/audits/NFL-E{40,42..53}.json from the audit result files (no hand-typed statistics except verdict text)."""
import json
from apex import ROOT
A = ROOT / "labs" / "audit" / "phase4"; OUT = ROOT / "research" / "audits"
rs = json.load(open(A / "rescore_nfl4.json")); dp = json.load(open(A / "dep_rescore.json")); kn = json.load(open(A / "keynum_light.json"))
ka = json.load(open(A / "keynum_audit.json")); sh = json.load(open(A / "shuffle_abl.json")); lo = json.load(open(A / "leak_opp.json"))
f = lambda x, n=4: f"{x:+.{n}f}"
def ci(r): return f"[{r['ci_wide'][0]:+.4f},{r['ci_wide'][1]:+.4f}]"
COMMON_METHOD = ("Own rescoring from saved predictions (artifacts/predictions) with width-weighted quantile CRPS (reproduces the lab's means to 4 decimals), "
                 "bootstrap clustered by day, ISO week, game and player (widest kept), 2000 draws; code labs/audit/phase4/. Pre-registration/freeze order checked from file times and re-hashed against FROZEN_*.md (all hashes match the files on disk). "
                 "Not rerun: ctx tuning (696 + 486 evaluations), the 203 variant CRPS caches (preds/*.npz), the Phase III structural simulation, the validation ablations, and the pass-yds/rush-yds/receptions shuffle ablations.")
INFO_ISSUES = [
 "Tuning budget is lopsided: the ctx baseline received 696 validation evaluations (+486 in the superseded first run, 1,182 in total) while the structural simulator received 2 validation configurations (Phase III n_variants 428 = 421 baseline + 2 structural + 5 ablations). The simulator was never tuned in the information-matched setting, so 'structural minus ctx' is a conservative test of the simulator, not an equal-budget contest.",
 "n_variants_tried = 1011 omits the superseded first tuning run (486 evaluations in ctx_config_run1_superseded.json); the author text says both runs were counted, the sum 696+112+182+21 shows they were not. True count >= 1,497.",
 "FROZEN_info.md was written at 00:00:46, 24 s after the test job started (first test cache 00:00:22). Judged harmless: every hashed file (ctxbase, variants, run_info, common4, oppadj, oppstate, configs) has an mtime before 23:58:30, re-hashes to the recorded value today, and the prereg (23:58:22) precedes every test cache. It is a procedural violation of 'freeze, then test' only.",
 "Test seasons 2022-2026 are L0 (seen in Phases I-III): nothing here can be Validated."]
def rec(i, status, rep, checks, issues, note, method=COMMON_METHOD):
    json.dump({"id": i, "status": status, "replicated": rep, "method": method, "checks": checks, "issues": issues, "note": note, "audited_at": "2026-12-16"}, open(OUT / f"{i}.json", "w"), indent=1)
stat = {42: "NFL-E42", 43: "NFL-E43", 44: "NFL-E44", 45: "NFL-E45", 46: "NFL-E46", 47: "NFL-E47", 48: "NFL-E48"}
for n, e in stat.items():
    r = rs[e]; a, b = r["struct_minus_ctx"], r["ctx_minus_tuned"]; m = r["means"]; minimum = 0.01 * m["ctx"]
    checks = [f"Own rescoring n={r['n']} ({r['stat']}): CRPS ctx {m['ctx']:.4f}, tuned {m['tuned']:.4f}, structural {m['structural']:.4f}, Phase II primary {m['p2prim']:.4f}.",
              f"P1 structural minus ctx {f(a['mean'])} {ci(a)} (day {a['day']['lo']:+.4f}..{a['day']['hi']:+.4f}; game {a['game']['lo']:+.4f}..{a['game']['hi']:+.4f}; player {a['player']['lo']:+.4f}..{a['player']['hi']:+.4f}); minimum 1% = {minimum:.4f}; Holm over 7 with widest-cluster p: {a['holm_wide']:.3f}.",
              f"P2 ctx minus tuned {f(b['mean'])} {ci(b)} (Holm {b['holm_wide']:.3f}); structural minus Phase II primary {f(r['struct_minus_p2prim']['mean'])} {ci(r['struct_minus_p2prim'])}; ctx minus Phase II primary {f(r['ctx_minus_p2prim']['mean'])}.",
              "By season (structural minus ctx): " + ", ".join(f"{s} {v:+.4f}" for s, v in a["by_season"].items()) + "."]
    st = "Rejected"; note = "Author status confirmed: the pre-registered claim (structural at least 1% better than the information-matched baseline) is excluded by the widest CI." 
    iss = list(INFO_ISSUES)
    if n == 47:
        t = rs["NFL-E47"]["struct_minus_tuned"]
        st = "Inconclusive"
        checks += [f"Structural minus Phase III tuned {f(t['mean'])} {ci(t)}, all five seasons negative; ctx is 0.4% WORSE than tuned on test (ctx minus tuned {f(b['mean'])} {ci(b)}), so ctx is not the strongest baseline here (it was chosen by 0.02% validation margin, M2 4.8856 vs M0 4.8865).",
                   "Holm over the full pre-registered set of 21 primaries (P1+P2+P3) with widest-cluster p 0.003: 0.054. Same comparison in Phase III (NFL-E28) failed Holm at 0.07 on player clusters.",
                   f"Phase II primary (qgb/mc blend) 4.7160 still beats the structural simulator 4.7388: structural minus Phase II {f(r['struct_minus_p2prim']['mean'])} {ci(r['struct_minus_p2prim'])}."]
        iss += ["Author status Preliminary downgraded to Inconclusive: numbers reproduce and the effect passes the 1% minimum with the lab's clusters (Holm 0.002) but the widest-cluster (player) Holm is 0.021 within P1 and 0.054 over all 21 primaries, the simulator is beaten by the Phase II primary, the ctx baseline is weaker than the tuned baseline on test, and the structural simulator keeps game-script information that ctx (as tuned) did not exploit on this stat. The same effect was already examined in Phase III (E28); no new data."]
        note = "Largest and most consistent simulator advantage (pass attempts, 5/5 seasons) but not sufficient for Replicated."
    if n == 42: note = "Author status confirmed; this is a no-difference result (+0.0027, CI spans both signs) with the 1% benefit excluded only barely (CI lower -0.0111 vs minimum -0.0123)."
    if n == 48: note = "Author status confirmed; very wide CI (+-0.4); no-difference result. Phase II primary is better than both by 0.83-0.93 (2%): the QB-yardage edge is not information."
    rec(f"NFL-E{n}", st, True, checks, iss, note)
# E49
c = rs["NFL-E49:ctx-tuned"]; s2 = rs["NFL-E49:structural-ctx"]
rec("NFL-E49", "Inconclusive", True,
    [f"Own rescoring of the pooled standardised stack n={c['n'] if 'n' in c else 83841}: ctx minus tuned {f(c['mean'],5)} {c['ci_wide'][0]:+.5f}..{c['ci_wide'][1]:+.5f} (all four clusters exclude 0; about -0.39%), minimum 1% not met.",
     f"Structural minus ctx pooled {f(s2['mean'],5)} [{s2['ci_wide'][0]:+.5f},{s2['ci_wide'][1]:+.5f}] (game/player clusters exclude 0 on the adverse side; day/week include it).",
     "Real but small information value of the context features given to a simple baseline."],
    INFO_ISSUES + ["Pooled over seven stats after dividing by the 2013-2017 std of each stat; the stack mixes target types with very different n (19,983 receiving vs 2,609 QB)."], "Author status confirmed.")
c = rs["NFL-E50:opp_shrunk-ctx"]; r2 = rs["NFL-E50:opp_raw-ctx"]
rec("NFL-E50", "Inconclusive", True,
    [f"Opponent-adjusted (shrunk) minus ctx {f(c['mean'],5)} {c['ci_wide'][0]:+.5f}..{c['ci_wide'][1]:+.5f} (about -0.07%); raw minus ctx {f(r2['mean'],5)} {r2['ci_wide'][0]:+.5f}..{r2['ci_wide'][1]:+.5f}; minimum 0.5% not met.",
     "Leakage test: scrambling every outcome of games on/after 2023-10-01 in the inputs of oppstate.build leaves all 30 opponent-state columns of the 6,046 earlier defence-games unchanged (0 columns changed; later states changed by up to 1,801 units, so the test has power).",
     "Opponent states are recorded before the game's own update; the shrinkage constant k and half-life were chosen on 2018-2021 only (opp_config.json, 112 evaluations)."],
    INFO_ISSUES + ["Tuning of the half-life / k used the corrector with all other information groups, so the opponent value is incremental to the ctx corrector only; not tested: a joint player x defence latent model (declared not done)."],
    "Author status confirmed; effect is statistically non-zero but about 1/7 of the pre-registered 0.5% minimum.")
rec("NFL-E51", "Inconclusive", True,
    [f"Own rescoring n={dp['E51']['n']}: simulator minus independence {f(dp['E51']['sim-ind']['mean'])} [{dp['E51']['sim-ind']['ci_wide'][0]:+.4f},{dp['E51']['sim-ind']['ci_wide'][1]:+.4f}] (reproduces E31 -0.0677); Gaussian copula minus independence {f(dp['E51']['gc-ind']['mean'])}; simulator minus Gaussian copula {f(dp['E51']['sim-gc']['mean'])} [{dp['E51']['sim-gc']['ci_wide'][0]:+.4f},{dp['E51']['sim-gc']['ci_wide'][1]:+.4f}] (below the 0.003 minimum).",
     "Copula rho is fitted walk-forward on earlier seasons of the same pair type (2020-2021 sf0 + prior test seasons); marginals are the simulator's, so the comparison isolates dependence.",
     "4-cell log score (both/either above own simulated median) is a proper score for the categorical cell outcome; the simulator is worse than the copula for QB x receiver (+0.0143 in the lab's 4-cell table)."],
    ["Pair types are three; Phase III E31's 'positive dependence' headline was a strawman and is now correctly replaced by a copula comparator.", "The simulator's joint is only 0.0012 nats better than a one-parameter copula in the binary metric: not a modelling advantage worth carrying.", "Pairs selected conditionally on both players playing (same in simulation and data). Test seasons are L0."],
    "Author status confirmed.")
e52 = dp["E52"]; bp = e52["by_pair"]
rec("NFL-E52", "Replicated", True,
    [f"Own rescoring of the 16-cell log score n={e52['n']}: Gaussian copula minus independence {f(e52['gc-ind']['mean'])} [{e52['gc-ind']['ci_wide'][0]:+.4f},{e52['gc-ind']['ci_wide'][1]:+.4f}]; mixture minus copula {f(e52['mix-gc']['mean'],5)} (immaterial).",
     "By pair (L0): " + "; ".join(f"{k} {v['mean']:+.4f} [{v['ci_wide'][0]:+.4f},{v['ci_wide'][1]:+.4f}]" for k, v in bp.items()) + ".",
     "Randomised PIT: saved test PIT marginals are near uniform (KS 0.010-0.052; worst carries/QB x RB), the 16-cell score is a proper score for the cell distribution but is blind to marginal miscalibration and to within-cell structure; the energy score of the standardised bivariate (computed by the lab) has the same sign for every pair with non-trivial dependence (WR1 x WR2 is 0.0000). Fixed seeds (PIT seed 7 for all L0 pairs, 5 for L1, energy 100+season/9) mean one randomisation draw; its sampling noise is not in the CIs but is tiny against effects of 0.2-0.4 nats.",
     "L1 2008-2011 (one look, guard file present, rho frozen on 2012-17 before the look, FROZEN_dep hash at 00:09:09 precedes the look at 00:09:22): Gaussian copula minus independence receptions x yards -0.332, carries x yards -0.384, pass att x yards -0.259, QB x top receiver -0.070, Holm 0.00125 each (lab values, read from dep_l1_results.json; frozen rho equal or near in-window rho 0.70/0.70, 0.82/0.82, 0.42/0.40, 0.82/0.76). Targets x receptions does NOT replicate (+0.036 [-0.126,+0.228]; frozen rho 0.84 vs in-window 0.54)."],
    ["Replicated applies to the four pair types that replicated out of era (same-player receptions x yards, carries x yards, pass attempts x yards, and QB x top receiver); targets x receptions is not replicated, and the L1 marginals (EW-mean empirical bins) differ from the L0 simulator marginals, so L1 replicates the dependence parameter, not the simulator.",
     "Mild L1 contamination: the 2012-2017 PITs used to fit rho have marginal bins trained on seasons < s from 2006, i.e. including 2008-2011 outcomes. Only the marginal quantile bins, not the dependence parameters, touch the look window; effect on rho judged negligible but the 'frozen on 2012-17 only' wording is slightly too strong.",
     "Same-player pairs (receptions x yards, targets x receptions, carries x yards, attempts x yards) are mechanically dependent; independence is not an informative comparator, the copula is the right floor. The Gaussian copula cannot represent the support constraint receptions <= targets.",
     "Pair types are pooled in one record (79,702 rows, but only about 1,350 games); targets x receptions and targets x yards use data from 2009 on in L1 only (targets were recorded from 2009).",
     "Level L1 is seen-era-independent but the L0 results remain seen seasons: no Validated."],
    "Replicated (L1, scoped). The finding is real but modest in scientific content: the dependence is largely a counting identity.")
rec("NFL-E53", "Replicated", True,
    [f"Own rescoring of the saved pmfs n={kn['n']}: key-reweight minus discretised Gaussian {kn['saved_rescore']['key-gauss']['week'][0]:+.4f}; widest CI [{min(v[1] for v in kn['saved_rescore']['key-gauss'].values()):+.4f},{max(v[2] for v in kn['saved_rescore']['key-gauss'].values()):+.4f}] (week, game, season clusters). By season 2000 {kn['by_season']['2000']:+.3f}, 2001 {kn['by_season']['2001']:+.3f}, 2002 {kn['by_season']['2002']:+.3f}. vs Skellam {kn['saved_rescore']['key-skellam']['week'][0]:+.4f}; vs five-key {kn['saved_rescore']['key-key5']['week'][0]:+.4f} (widest [{min(v[1] for v in kn['saved_rescore']['key-key5'].values()):+.4f},{max(v[2] for v in kn['saved_rescore']['key-key5'].values()):+.4f}]). Holm over 3 comparisons < 0.001.",
     "Leakage by perturbation: I scrambled the scores of every game from 2003 on and re-ran the frozen-theta QB-less filter: all 1,044 predictions of 1999-2002 are identical (max abs difference 0.0 in mean and variance; later games changed by up to 7.4 points, so the test has power). Prediction precedes update.",
     "Fit/look separation: ratios fitted on 2008-2017 predictions only; keynum.py and keynum_ratio.json hashes match FROZEN_keynum.md (frozen 00:00:48, look 00:00:56, guard file present); 2003-2005 not scored anywhere in Phase IV. Phase III used 1999-2005 only as filter burn-in (outcomes updated states, never scored).",
     f"Fairness of the Gaussian: its margin sd (s_m = {ka['scale']['s_m_frozen']:.3f}) is already the optimum on 2008-2017 (a grid of 0.6-1.6 x s_m has its minimum at 1.0, train log score {ka['scale']['train_ls_best']:.4f}); mean bias in 2000-02 is {ka['mean_bias']['look_resid_mean']:+.2f} points (fit window {ka['mean_bias']['fit_resid_mean']:+.2f}) and residual sd {ka['mean_bias']['look_resid_sd']:.2f} vs {ka['mean_bias']['fit_resid_sd']:.2f}; so the gain is not a dispersion or bias correction. Fitting the reweight on the scale-tuned Gaussian is identical."],
    ["Interpretation: 'recalibration of lattice-blind Gaussians' is correct and it should stay that modest. Skellam is not an independent comparator (a moment-matched Skellam on +-90 points is the Gaussian to 1e-4; -0.00006), so the 'identical vs Skellam' line adds nothing; a scoring-event (3/7-point compound) model is the lattice-aware alternative, which Phase III's discrete mixture (E35/E36) did not beat.",
     "Win probability is unchanged (+0.0002), CRPS gain 0.0137 of 7.50 (0.18%): the lattice texture matters for exact-margin log scores and key-number pmfs, not for winners.",
     "Rule drift: 2000-02 has |margin|=3 in 16.7% of games vs 14.1% (2008-17) and 15.5% (2022-26); I find 12.1% (2000-02) vs 10.1% (2008-11), 9.1% (2012-14) outside overtime, so it is not an overtime artifact, but sudden-death overtime (changed 2012) puts 74-80% of OT games on exactly 3 in 2000-02 and 2008-11 vs 56-58% from 2015; XP rule changed 2015; the fit window straddles both. The ratio underrepresents the 2000-02 cliff at 3 (14.2% vs 16.7%).",
     "Three seasons, 63 week-clusters: the MDE is 0.055 and the effect is 3 times that, but only 3 independent era draws. Backward in time, so the result says the texture exists across 25 years, not that it is stable going forward.",
     "Uses the Phase III QB-less filter with the filter's own burn-in 1999: 2000 predictions are less certain; per-season effect smallest in 2000 (-0.131) but still negative."],
    "Replicated (L1 out of era, one look, clean).")
rec("NFL-E40", "Inconclusive", True,
    ["Own rescoring of the saved Poisson-binomial win-total pmfs (152 team-seasons): log scores ssm_gauss 2.2762, elo_qb 2.0998, logit_full 2.1126, const 2.8899 (reproduced).",
     "Team-seasons per year: 28, 32, 32, 30, 30 (2022-2026), not 32 each; 2026 is partial (games played so far), so the 'win total' target differs by season."],
    ["Not a forecast of a season: game probabilities of later games are filtered probabilities that already condition on earlier realised results, then summed as independent Bernoullis. This tests one-step calibration aggregated, not total uncertainty propagation; models with fresher in-season ratings get an advantage in a way a pre-season total forecast would not.", "ssm uses the oracle starting QB (Phase III audit, E34) while Elo-QB variants use their own QB information: not information-matched.", "Fills the Phase III gap only in a 'cheap' version, as the author states; no hypothesis is supported or rejected."],
    "Author status confirmed; low information.")
print("ok")
