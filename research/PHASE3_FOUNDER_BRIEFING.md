# APEX Phase III Founder Briefing — Advanced Predictive Modeling, Audit, and Release

Date: 2026-12-15. Every number below comes from a saved experiment, an independent audit file, or the ledger.
Nothing is Validated prospectively. Phase III's headline is **negative-to-modest**: most sophisticated models did not beat
well-tuned simple baselines. That is a finding, not a failure of effort.

## 1. Bottom line

- **191 experiments** across three phases. Phase III: 71 audited — **0 Validated, 10 Replicated, 38 Inconclusive, 23 Rejected**.
  (Phase II: 22 / 28 / 8; Phase I: 11 carry "Validated", which means retrospective, seen seasons, original criteria only.)
- **Genuine predictive improvements** (small, retrospective, audited):
  1. NBA participation features (BB-E19): log loss −0.0129 [−0.0142, −0.0115] vs the Phase II model; but only **−0.0020** vs a boosted
     baseline without the empirical-Bayes layer — the gain is workload/Kalman/vacancy *features*, not hierarchical shrinkage.
  2. NCAA conference-aware dynamic filter (BB-E50/E57): −0.0075 vs tuned Elo; 2008–10 untouched seasons −0.0087 vs Elo (Replicated for
     that comparison). Against the Phase I logistic model only −0.0011 [−0.0023, +0.0001] (Inconclusive). Gain concentrates in
     non-conference and early-season games.
  3. Tennis dynamic ratings, out of era (TEN-E25): ATP 1996–99 −0.0046 [−0.0071, −0.0022], Holm 0.01 — Replicated. The in-era
     versions (TEN-E19/E20, −0.0039/−0.0035) fail multiplicity (Holm 0.20/0.13).
  4. MLB suspended-game leakage fixed (36 game ids). Corrected reruns match Phase II within 0.0004 (MLB-E20/E21/E24 Replicated).
- **Infrastructure, not predictive improvement:** resource manager, shadow-forecast plumbing, terminal pages, public release.

## 2. Final audit results (Phase III)

| Workstream | Replicated | Inconclusive | Rejected | Notes |
|---|---|---|---|---|
| Basketball (BB-E19..E58) | 2 | 21 | 0 | E19, E57 Replicated; leakage clean except a small look-ahead in RAPM `sigma2` (not a primary) |
| NFL / MLB / Tennis (33) | 4 | 14 | 15 | NFL-E36 key-number reweight: −0.127 log score, out of sample (fit 2008–17, test 2022–26) but exploratory and not a model gain |
| Mathematics (MATH-E25..E44) | 4 | 3 | 8 | E40 conformal pooled −0.99% is a pooling artefact (experiment-level mean −0.14% [−0.61, +0.26]); downgraded to Inconclusive |

Audit specifics asked for in the directive:
- **NBA participation:** reproduces; real but small; mechanism corrected (features, not EB).
- **NCAA hierarchical ratings:** beats tuned Elo, does not demonstrably beat the Phase I logistic model.
- **NFL scoring-margin distribution:** the Gaussian ignores the score lattice (P(|margin|=3) observed 0.155 vs Gaussian 0.054);
  a key-number reweight improves log score by 0.127 and CRPS by 0.020 while win probabilities barely move. Useful for distributions,
  exploratory status, needs a pre-registered replication on unseen seasons.
- **NBA shot attempts / shooting probability:** points decomposition −0.0159 CRPS vs a strong simple baseline (minimum 0.02) — Inconclusive;
  rebounds/assists/3PA/3PM negligible; copula PRA gain ~0.012–0.015 (below the 0.03 minimum), reproduces pts–3PM correlation 0.59 vs 0.67 observed.
- **Tennis dynamic ratings:** see above.
- **MLB suspended games:** confirmed fixed; regression test has power (the uncorrected pipeline leaks).
- Leakage: none found by perturb-the-future tests in NFL, MLB, tennis, NCAAM, minutes, performance filters, math filters.
- Nothing is Validated because every Phase III test season had been seen.

## 3. Most important negative findings

- Dynamic latent strength did not beat tuned Elo in NBA (−0.0086, Inconclusive), NFL (+0.0088, Rejected), MLB (0), ATP (−0.0002), WTA (−0.0004).
  Like-for-like memory: NBA 0.07, NFL 0.25, ATP 0.35, WTA 0.42 (the earlier "NBA 0.9 vs others ~2 seasons" ignored the offseason shrink).
- RAPM (ridge, box prior, Kalman, synergy) did not beat tuned WOWY; roster strength beat injury adjustment.
- NFL structural workload simulators lost to tuned baselines on six of seven targets (the Phase II blend is still 0.023 better on pass attempts);
  the −0.068 "joint dependence" gain was against an independence strawman.
- NFL state-space and compound-score models: worse than Elo / Gaussian.
- Additive quantile regression ≈ the Phase II boosted blend (non-inferior within 1%, no improvement).
- Conformal recalibration of quantiles −0.035% (Rejected); parameter-uncertainty propagation no effect.
- Physics "carry index" for MLB worse than park factors + linear weather.
- Oracle-QB backtests flatter NFL models (the P(starter) mixture costs +0.0036 log loss).
- Premise rejected: 95%+ NCAAM favourites are ~1.7% of log loss.

## 4. Models, formulations, rationale (implemented)

Hierarchical empirical-Bayes rate shrinkage; Kalman state-space strength (diagonal approximation, documented as such); conference-prior
Kalman filter with student-t heteroscedastic margin head; ridge/box-prior RAPM; Gaussian-copula PRA; participation × conditional-minutes
mixtures; structural NFL volume simulators; PA-level multinomial dynamic MLB model; tennis dynamic filter; additive quantile regression;
conformal wrappers; Laplace parameter-uncertainty. Equations and code references: `docs/MODELS.md`. Not built: MLB game simulator, opponent-adjustment
experiments MATH-E32/E33, NBA GAM/QR (E37), copula experiment E38, tennis ablations, NFL E38/E40, minutes horizon experiment.

## 5. Final model designations (no replacements)

See `research/MODEL_DESIGNATIONS.md`. Production roles stay with models already forecasting (nba-v2.1, ncaam-v2.0, nfl-v2.0, tennis winner logit_strong).
Shadow challengers (recorded beside production, never replacing it): **nba-v3.0-pplay-shadow** (BB-E19) and **ncaam-v3.0-kf** (BB-E50/E57).
Their frozen specs, pairing rules and look schedule are in that file. MLB has no live plugin (off season).

## 6. Prospective operations

- Ledger: **1,178 records, 922 distinct events, 9 event dates**, 8 model versions, hash chain verified, 9 anchors. 198 outcome records;
  219 scored forecast records on **2 dates**.
- Records ≠ events ≠ dates ≠ independent observations: the six scored model versions have at most ~11 scored games on one or two dates.
  No prospective performance claim is supportable yet. `/prospective` and `research/PROSPECTIVE_MODELS.md` report records, games and dates separately.
- Scheduler `local.apex.daily` (six slots) loaded, reinstalled today with standard priority and BLAS/OpenMP thread caps; overlap prevented by a lock.
- Shadow plumbing: dry run gave 200 participation and 92 NCAAM shadow records with all required fields; the scheduler records them at its next slot.

## 7. Computational resource management

`apex/resources.py`: at most two heavy jobs via kernel file-lock slots, `nice 10`, BLAS/OpenMP thread caps (default 2, set in `apex/__init__.py` and the launchd plist),
`python -m apex.resources status|run`. Load fell from ~50–120 (earlier) to 3–6 with five agents running. Disk: 553 GB free.

## 8. Alternative intelligence

Monid $0.25 pilot is prepared but **cannot run** without `--execute`, an explicit spend variable, and an X-terms acceptance variable (the endpoints scrape X; kept excluded).
Nothing spent. Free-source evaluation plan: `research/reports/free_source_evaluation_plan.md` (official NBA injury PDF, nflverse injuries, Bluesky public API).
Unresolved permissions: NBA.com database clause, ESPN automated-extraction terms (collectors still running privately; not published), team feeds, football-data.co.uk (excluded).

## 9. Software and terminal

Dashboard: 12 pages preserved, data-freshness headers, evidence legend, audit-status panel, loading/empty/error states, mobile menu, demo mode
(`APEX_DEMO=1`, synthetic data, banner). `npm test` 25 pass; `tsc` clean; build ok. Python: 103 tests collected.
Open the dashboard: `cd web && npm run build && npm start` then http://127.0.0.1:3000 (demo: `APEX_DEMO=1 npm start`).

## 10. Remaining limitations

Power: NFL game MDE ≈ 0.012 win log loss (1,340 games); NCAAM kf vs Phase I logit needs ~14,800 games; only the participation shadow is plausibly testable within a season.
Seen test seasons everywhere; no model has a prospective result worth reporting. No production model has an `apex.freeze` spec hash yet (NFL/MLB lack FROZEN.md). Several defects found by auditors are documented, not all fixed.

## 11. Decisions that need you

1. ESPN scoreboard/summary collectors (basketball forecasts depend on them): keep, pause, or replace? Public repo excludes ESPN data either way.
2. Monid pilot: requires explicit spend authorization and an X-terms decision; recommended: do not run, use free sources.
3. Original-code licence (recommendation in `docs/LICENSE_DECISION.md`: Apache-2.0 for code); none applied.
4. GitHub release status: see §12.

## 12. GitHub

- Authenticated account (verified with `gh auth status`): **m62153709-max**. No other repository touched; no `apex` repo existed beforehand.
- **https://github.com/m62153709-max/apex** — **public**, release **v0.1.0** (https://github.com/m62153709-max/apex/releases/tag/v0.1.0), 12 topics set.
- Built as a sanitized copy with a fresh two-commit history (author is the GitHub no-reply address). The private research history stays local only:
  it contains your personal email on every commit and home paths, so it must never be pushed.
- Security audit (`research/release/SECURITY_AUDIT.md`, private): 0 credentials/tokens in tree or history; personal email and 3 home-path files handled by the builder
  (rewrites or blocks; scan clean); logs, plist, lock files, raw data (8.3 GB), predictions (3.2 GB), ledger, Monid outputs and X material excluded.
- Data licensing (`DATA_SOURCES.md`, public): code, protocols, reports, audit/experiment JSON metrics, aggregate leaderboards, demo data published; raw data, live ledger,
  per-event player forecasts excluded. Unread terms: Sackmann, x.com, monid.ai, Baseball Savant, ESPN robots. football-data.co.uk (bots/data-training forbidden) excluded.
- CI (GitHub Actions): Python job and web job both green on the final commit; a clean clone ran `uv sync`, 90 tests passed (13 skipped for absent private data) and the synthetic example.
- README, docs/ (8 technical documents), CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue/PR templates present. **No LICENSE applied** (decision for you; recommendation Apache-2.0 for code).
- Remaining blockers: none for code publication. Open: licence choice; whether ESPN-derived collection should continue privately.

## 13. Next steps (five)

1. Pre-registered replication of NFL key-number margin distribution on untouched seasons (2003–05 and earlier).
2. Run the BB-E19 shadow to ~470 games at hours_to_tip ≤ 2; promote only on the frozen look schedule and independent audit.
3. Freeze NFL/MLB specs (`apex.freeze`) and write FROZEN.md before the next season's forecasts.
4. NBA player-stat models: tune equally strong baselines for 3PA/points, then test teammate-availability simulation (2–5% CRPS signal).
5. Free-source injury/lineup timing study (T-6h…T-30min) once ~100 Questionable/Doubtful events are archived.
