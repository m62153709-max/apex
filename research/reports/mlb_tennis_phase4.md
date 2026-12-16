# MLB event-level simulator (MLB-E26..E29) and tennis filter ablations (TEN-E27/E28), Phase IV (2026-12-16)
Pre-registration `mlb_tennis_phase4_prereg.md` (+ section 5 amendments). Frozen specs: `labs/baseball/phase4/FROZEN.md`, `labs/tennis/phase4/FROZEN.md`. All statuses are author statuses, unaudited.
Test seasons 2024-26 are SEEN (L0): nothing here can be Validated. State: `labs/baseball/phase4/STATE.md`.

## Data actually on disk
Retrosheet event files: 2005, 2011-2014 (replication labs only) and 2015-2026. For 1990-1999 only game logs (`gl1990..gl1999`, 21,511 usable games) exist; 1990s event csvs exist upstream (HEAD 200) but were not fetched, so no event-level untouched era was possible. The 1990s check is team-level run distributions.

## MLB simulator
Spec: frozen MLB-E25 dyn_full PA model (refit reproduces saved probabilities exactly, max diff 0.0; simulator decomposition matches to 7e-8), empirical base-out transitions (990,596 blocks, 2016-21), pitch-count pmfs, starter exit hazard (4.4%/PA) and reliever hazard (16.3%/PA), composite bullpen, extra-inning runner, walk-off cap. Validation chose u=0 (no ability draws), sigma_g=0.06 (differences between the six settings were within Monte Carlo noise). Known limitation: the frozen PA model treats switch hitters as right-handed; no substitutions.
Test n = 7,280 games; N = 3000 sims (full, S_only), 1500 (L_only, none). MC floor on win log loss 1/(2N) = 0.00017 / 0.00033.

Win log loss (test): with_starter 0.67895, no_announcement 0.68106, Elo 0.68151, log5 0.68215, Pythagorean 0.68122; sim full 0.68044, S_only 0.68099, L_only 0.68181, none 0.68220; stack(S_only, with_starter) 0.67835.
Total-runs CRPS: nb_with_starter 2.4496, nb_no_announcement 2.4556; sim full 2.4477, S_only 2.4505, L_only 2.4577, none 2.4580. Margin CRPS: nb_with_starter 2.4582; sim full 2.4555, S_only 2.4565, none 2.4649.

| id | comparison | delta [95% CI] | minimum | Holm (m=9, partial) | status |
|---|---|---|---|---|---|
| P1 | S_only - with_starter, win ll | +0.00204 [-0.00052,+0.00456] | -0.002 | 0.86 | Rejected (gain excluded) |
| P2 | none - no_announcement, win ll | +0.00115 [-0.00116,+0.00347] | -0.002 | 1.0 | Inconclusive |
| P3 | S_only - nb_with_starter, total CRPS | +0.00099 [-0.00895,+0.01093] | -0.02 | 1.0 | Inconclusive |
| P4 | same, margin CRPS | -0.00173 [-0.00865,+0.00529] | -0.02 | 1.0 | Inconclusive |
| P5 | S_only - nb_tie, extra-innings ll (recalibrated) | +0.00063 [-0.00008,+0.00137] | -0.002 | 0.77 | Rejected |
| P6 | full - none, win ll (information value) | -0.00176 [-0.00431,+0.00054] | 0.002 | 0.93 | below value threshold |
Monte Carlo noise corrected values do not change any verdict. Models: MLB-E26 (win; status Rejected), E27 (total; Inconclusive), E28 (margin; Inconclusive), E29 (extras; Rejected).
Conclusion on win probability: the simulator is no better than the Phase II logistic with starter (+0.0020) and on a par with tuned Elo/log5/Pythagorean (S_only minus log5 -0.0012, minus Pythagorean -0.0002, minus Elo -0.0005, all CIs span zero). A 2-parameter stack gains -0.0006 [-0.0017,+0.0006] over with_starter.
Run distributions: totals and margins are equal to independent NegBin within +-0.01 runs of CRPS. Mean total runs: observed 8.879, sim S_only 8.869. Calibration weaknesses: the simulator overpredicts extra innings (10.1% vs observed 8.7%; NegBin tie proxy 10.3%) and underpredicts shutouts (6.4%/5.3% vs 7.0%/6.1%); pooled runs-per-half-inning total variation distance 0.0089 for regulation innings (extras 0.039/0.033), P(0 runs) in the first inning 0.725/0.711 vs 0.730/0.693 observed. Totals variance is underdispersed on validation (17.8 vs 20.1).

## Information value (game level; seen test seasons)
Win log loss: starter alone (S_only - none) -0.00121 [-0.00347,+0.00090]; lineup alone (full - S_only) -0.00055 [-0.00183,+0.00075]; lineup with starter unknown (L_only - none) -0.00039; both (full - none) -0.00176 [-0.00431,+0.00054]. Phase II: starter-known logistic vs not -0.0021 [-0.0035,-0.0008].
Total-runs CRPS: starter alone -0.0075 [-0.0141,-0.0011]; lineup alone -0.0029 [-0.0064,+0.0008]; both -0.0104 [-0.0173,-0.0029]. Margin CRPS: starter -0.0085 [-0.0147,-0.0025]; both -0.0095 [-0.0170,-0.0031].
Reading: knowing starter and lineup is worth about 0.002 nats per game (0.3% of log loss) and about 0.01 runs of total CRPS (0.4%); precisely, the run distributions show a clearer information value than the win probability, but all are small.

## 1990s team-level check (game logs, test 1996-99, n = 9,360 games, one look)
Inning-level simulator vs NegBin of the same mean: team-runs CRPS +0.00259 [+0.00046,+0.00468] (Q1 Rejected: worse), total CRPS +0.00780 [+0.00364,+0.01203] (Q2 Rejected), extra-innings log loss +0.00039 [-0.00044,+0.00121] (Q3 Rejected/Inconclusive), margin CRPS -0.00650 [-0.00872,-0.00428] (secondary: better because the independence assumption is wrong for margins). Extra-innings frequency: observed 8.7%, sim 9.2%, NegBin tie 9.5%. Shutouts observed 5.0%/4.0%, sim 4.4%/3.8%, NegBin 4.4%/4.1%.

## Tennis ablations (TEN-E27 ATP n_test 8,786, TEN-E28 WTA 7,814; seen seasons; same 220-evaluation search for every variant, cold and warm starts agree)
Calibrated log loss on test (delta = full minus variant, negative favours full; tournament-week cluster bootstrap; Holm over m=10):
| variant | ATP | WTA |
|---|---|---|
| dyn_full | 0.6175 | 0.6095 |
| remove uncertainty inflation | -0.00015 [-0.0007,+0.0004], Holm 0.61 | -0.00044 [-0.0011,+0.0002], 0.39 |
| remove surface | -0.00326 [-0.0061,-0.0006], Holm 0.105 | -0.00165 [-0.0036,+0.0002], 0.23 |
| remove time evolution (static ability) | -0.01421 [-0.0188,-0.0097], 0.005 | -0.01687 [-0.0212,-0.0125], 0.005 |
| remove hierarchy (independent per-surface states) | -0.00535 [-0.0086,-0.0023], 0.005 | -0.00604 [-0.0097,-0.0025], 0.005 |
| tuned Elo with surface blend (baseline) | 0.6213; full - Elo -0.00385 [-0.0073,-0.0005], 0.128 | 0.6130; -0.00349 [-0.0062,-0.0008], 0.084 |
| Elo without surface blend / plain Elo | 0.6229 / 0.6256 | 0.6148 / 0.6192 |
Reading: time evolution and the hierarchy are the load-bearing parts; surface offsets add 0.002-0.003; uncertainty inflation adds nothing. The full filter beats the strongest Elo (with surface blend) by about 0.0035-0.0039 per match, point estimates exceed the 0.002 minimum but the Holm-adjusted p-values (0.13, 0.08) do not clear 0.05; status Inconclusive for both tours.

## n_variants_tried
MLB: 6 simulator settings + 600 team-baseline grid cells + 4 information variants + 3 recalibrations. 1990s: 4 shrinkage values + 4 scale iterations (20 counted). Tennis: 2,591 (ATP) and 2,556 (WTA) search evaluations including the Phase III optima.
