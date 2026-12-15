# APEX literature review (2026-12-13)

75 entries in `papers.json`: 5 fulltext (targeted sections, not cover to cover), 57 abstract, 13 search snippet. 17 cross-sport hypotheses in `../hypotheses/cross_sport.json`.

How to read this: "rank" is a weighted score (relevance .35, rigor .25, data .2, reproducibility .2) from scores I assigned by judgement, mostly without reading the full paper. It is a triage order, not a quality verdict. Claims marked abstract or snippet need checking against the article before being relied on.

## Ranked synthesis

1. **Evaluation discipline comes first.** Use strictly proper scores (LIT-001), CORP reliability diagrams and decomposition (LIT-005) and paired loss-differential tests (LIT-013). Cluster by game: play-level outcomes are far less independent than row counts suggest (LIT-042).
2. **Shrinkage and partial pooling are the most dependable player-level tool.** LIT-015 and LIT-016 show raw current averages are poor predictors; LIT-017, LIT-018 (mandatory simple baseline) and LIT-068 extend this.
3. **Dynamic team or player strength is the core model family.** LIT-046, LIT-047, LIT-052, LIT-055, with margin or scoreline information added (LIT-069, LIT-070, LIT-074).
4. **Combine and recalibrate, but test it.** Linear pools of calibrated forecasts are miscalibrated (LIT-008); logit/extremising (LIT-009) and beta calibration (LIT-004) are cheap candidates. Simple combinations did well in M4 (LIT-011, secondary summary).
5. **The market is a hard benchmark, never a feature.** LIT-044 (model MAE 10.68 vs bookmaker 10.49, NFL 1971-77), LIT-055, LIT-062. Markets are not perfectly unbiased (LIT-060, LIT-061).
6. **Tennis has the most mature public baselines:** LIT-066, LIT-067, LIT-068, LIT-069, LIT-071, LIT-072.
7. **Physiology effects are real candidates but small and fragile.** LIT-022, LIT-027, LIT-020, LIT-021. Expect little log-loss gain over a good strength model.
8. **Psychology and game theory** give testable tendencies (LIT-033, LIT-034, LIT-035, LIT-038, LIT-040); whether they add pre-event forecast value is mostly untested in what I read.
9. **Luck bounds what a single competition can show.** LIT-053: winning score 0.52951 log loss, and even with true probabilities an entry wins only about 12-15% of the time in that field.

## Contradictions and open disputes

| Question | One side | Other side |
|---|---|---|
| Is ordinal distance a virtue in a scoring rule? | RPS preferred (LIT-006) | Log score beats RPS and Brier in simulation (LIT-007) |
| Which travel direction hurts? | Eastward, MLB home teams -3.5 pts (LIT-022) | Westward disadvantage, NBA/NHL/NFL (LIT-023); reanalysis finds data compatible with no effect (LIT-024, preprint) |
| Does rest or congestion matter? | Rest and congestion affect results (LIT-027, LIT-030); road back-to-backs raise injury (LIT-028) | No overall back-to-back injury effect (LIT-028); no load-management benefit (LIT-029, league-commissioned); rest days weakly related to pitching (LIT-020) |
| Workload ratio | ACWR predicts injury (LIT-031) | Ratio is conceptually and statistically flawed (LIT-032) |
| Hot hand | Classic null was biased (LIT-033); present in MLB (LIT-034) | Earlier consensus of no hot hand; out-of-sample forecasting value not shown in what I read |
| Do professionals randomise optimally? | Tennis win rates consistent with minimax (LIT-038, LIT-039) | Systematic MLB/NFL deviations (LIT-040); even LIT-038 finds serial dependence |
| Times-through-order penalty | Conventional view of a step at the third time through | Little evidence of discontinuity (LIT-019) |
| Tennis points iid? | iid rejected (LIT-065) | Departure described as small in later work (same search) |
| Fourth down | Strong, clear errors (LIT-041) | Only 48% of decisions callable with confidence (LIT-042) |
| Are neural nets calibrated? | Yes, 2005-era nets (LIT-002) | Modern deep nets are not (LIT-003) |
| Can models beat markets? | Positive returns reported (LIT-048, LIT-050, LIT-059) | Very hard (LIT-044, LIT-055). APEX does not test betting returns. |

## Top 10 reproduction targets (accessible data)

| # | ID | Target | Data | Success test |
|---|---|---|---|---|
| 1 | LIT-068 | Opponent-adjusted serve forecasting vs Barnett-Clarke (LIT-066) | TML | Same ordering on 2014-16, then 2017-25 |
| 2 | LIT-016 | EB/hierarchical batting prediction | Retrosheet | Naive worst on 2005; repeat 2015-25 |
| 3 | LIT-069 | Weighted Elo vs Elo (with LIT-067 families) | TML | Lower test log loss, CI excluding 0 |
| 4 | LIT-022 | Jet lag, 1992-2011 then 2012-25 holdout | Retrosheet game logs, MLB API | Two-sided, strength-adjusted eastward effect |
| 5 | LIT-052 | Cross-sport randomness and home advantage | nflverse, sportsdataverse, Retrosheet | League ordering on scores instead of market data (a departure from the paper) |
| 6 | LIT-027 | NBA rest and home advantage | sportsdataverse | Rest effect on 2004-06, then later seasons |
| 7 | LIT-058 | Calibration vs accuracy model selection, forecasting part only | sportsdataverse | Many rolling seasons instead of one; no returns |
| 8 | LIT-019 | Times through the order | Retrosheet/Statcast | Step terms add nothing out of sample |
| 9 | LIT-065 | Non-iid points | MatchCharting | Previous-point effect with player heterogeneity handled |
| 10 | LIT-034 | MLB hot hand | Retrosheet | Survives leakage-free ability and permutation bias check |

Data notes: MatchCharting is CC BY-NC-SA 4.0 (non-commercial, checked on the repository listing) and is a volunteer-charted, non-random sample. TML, nflverse, sportsdataverse, Retrosheet, Statcast and MLB API terms were not checked here; record them through `apex.data.fetch`.

## Gaps and limits of this pass

- Original articles for LIT-045, LIT-046 and LIT-070 were not opened; their URLs are citing works.
- LIT-023, LIT-024 and LIT-030 are snippet-level; LIT-023 and LIT-024 carry descriptive titles.
- LIT-058 has a 2025 corrigendum that I did not read.
- LIT-019 journal publication not verified. LIT-073 and LIT-024 are preprints.
- Thin coverage: NBA/NCAAB player-tracking work, MLB pitch-quality models, injury forecasting, tennis fatigue. No tennis-specific workload paper was searched.
