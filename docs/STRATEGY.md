# Strategy: single-sport specialisation (decided 2026-12-16)

This note summarises, for readers of the repository, why APEX moved from five sports in parallel to one primary sport, what condition could reverse that, and what is
honestly known today. Internal working documents: `research/STRATEGY_PIVOT.md`, `research/SPORT_SELECTION.md`. It is research planning, not a product plan: the project
places no wagers and gives no betting advice, and no model here is validated.

## Decision

- **Primary sport: NBA**, subject to a data gate. **Fallback: NFL.**
- Recorded in `ops/focus.json`. Paused: the tennis lab and the NCAAM plugin part (including the shadow model `ncaam-v3.0-kf`). Passive: football (cheap archiving and the `nfl-v2.0` forecasts continue as the fallback) and the intelligence lab (archival collectors only).
- Nothing was deleted. Code, data, research records, documentation and old ledger entries of paused work stay in place and are described as paused, not abandoned.
- Research effort is assigned to NBA components (see [NBA_ARCHITECTURE.md](NBA_ARCHITECTURE.md)). The planning allocation is about 35% data and information, 30% NBA modelling, 20% independent validation, 10% simulation and 5% software.
- Expansion to another sport comes only after the NBA has reliable pipelines, strong models and enough prospective evidence.

## Why the NBA

1. **The one large, prospectively resolvable effect.** Whether a player plays, given the official injury report, is by far the most informative variable found: dropping a player's own report status costs +0.143 log loss (BB-E59, independently audited as Replicated on seen seasons). Win-probability gains elsewhere are 0.002 to 0.01 log loss and need thousands of games to confirm; participation and minutes effects can be tested with tens to hundreds.
2. **Volume and cadence.** About 49 games a week with a daily information flow (injury reports, lineups), so independent prospective events accumulate faster than in a weekly sport.
3. **Athlete-level information matters** (who plays, how long, teammates' absences), which is where the audited gains have been.
4. **The alternatives are thinner.** The NFL is fully covered by open data but its audited headroom is thin, it plays weekly, and it is dormant after early February. Tennis and NCAAM depended on sources that are paused or not cleared; MLB has no cleared prospective path yet.

## The data gate and its consequence

Prospective evidence needs outcomes. After the ESPN pause (ESPN's terms were read as prohibiting automated extraction; see [../DATA_SOURCES.md](../DATA_SOURCES.md)), there is **no cleared, authorised free source of final scores and player box scores for new NBA games**. Free and cleared today: the official injury-report PDFs (a private-research reading of ambiguous terms), an expected-lineups archive, and partial scores (about 40% of games).

**Gate: by 2027-01-15** a cleared, authorised source of NBA final scores and player box scores must exist and be feeding outcome reconciliation. **If not, the NFL becomes the primary sport.** Closing the gap requires a maintainer decision (for example a free-tier account, or a small one-month paid subscription to a data provider); no such decision has been made, nothing has been bought and no account has been created.

## Honest status

- **Forecasting depends on a results source.** The NBA live layer runs without ESPN, and its wiring was approved by the independent auditor, which is a plumbing review and not a model validation. Model features go stale as completed results stop arriving; every record says so, and the layer stops forecasting when results are more than 10 days old (about 2026-12-25 at the time of writing).
- **The daily NBA research report** applies strict gates and may say "insufficient evidence"; its first edition did.
- **No model is validated.** The prospective ledger holds a handful of independent resolved games; the largest scored sample is far below the 100-game descriptive minimum.
- **Retrospective results are on seen seasons.** The NBA player work (Phase IV) is independently audited, with 3 Replicated, 3 Inconclusive and 1 Rejected of 7 experiments; Replicated is the ceiling.

## What would change the plan

- The gate is met: NBA stays primary; the next steps are an audit of the horizon-conditioned participation work, calibration monitoring, and the sample-size gates in the NBA architecture note.
- The gate is not met by 2027-01-15: the NFL becomes primary; the NBA collectors for injury reports and lineups can keep archiving so the work can resume.
- Any change requires the maintainer's decision; the research agents do not change `ops/focus.json` on their own.

## Not decided

The repository's own licence has not been chosen ([LICENSE_DECISION.md](LICENSE_DECISION.md)); until a licence file is added, all rights are reserved.
