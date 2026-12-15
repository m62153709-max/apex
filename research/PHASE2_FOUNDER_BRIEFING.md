# APEX Phase II founder briefing (2026-12-15)

Research output only; nothing here is betting advice. **Historical** = backtest on past seasons. **Prospective** = forecast recorded before the event in the append-only ledger. **Hypothetical** = proposal, untested.

## Bottom line
- Phase II ran 58 new experiments. An independent auditor judged all of them: **22 Replicated, 28 Inconclusive, 8 Rejected, 0 Validated.** Nothing is Validated because every test season had already been seen in Phase I (no clean holdout).
- The prospective ledger grew from 76 to 854 forecasts. The original 76 are byte-identical to the committed version. Only 181 have outcomes, so **no model can be rated yet.**
- Audit shrank several headline gains. About a third to a half of the basketball player gains came from baselines that ignored teammate absences, not from modelling.
- Not done: the new mathematics models (hierarchical Bayes, dynamic strength, quantile regression and so on), NCAAM Phase II, NBA lineup/RAPM, an MLB prospective plugin. See Limitations.

## 1. New experiments completed (historical)
| Lab | Experiments | Audited result |
|---|---|---|
| Basketball | BB-E09..E18 (10) | 7 Replicated, 3 Inconclusive |
| Football | NFL-E10..E21 (12) | 8 Replicated, 3 Inconclusive, 1 Rejected |
| Baseball | MLB-E08..E19 (12) | 4 Replicated, 8 Inconclusive |
| Tennis | TEN-E11..E16 (6) | 2 Inconclusive, 4 Rejected |
| Intelligence | INT-E05..E09 (5) | 5 Inconclusive |
| Replication | REP-E01..07, E20..25 (13) | 3 Replicated, 3 Rejected, 7 Inconclusive |

Per-experiment verdicts: `research/audits/<ID>.json`; reports in `research/reports/*_phase2.md`.

## 2. Prospective forecasts (as of 2026-12-15 ~06:47Z)
854 recorded, 181 scored, 652 awaiting results. All samples are tiny and the player rows come from two games, so they are correlated.
| Sport | Model | n | Result |
|---|---|---|---|
| NBA games | Phase I v1 / v2.0 | 11 / 11 | win log loss 0.620 / 0.612; accuracy 0.636 / 0.545 |
| NCAAM games | Phase I v1 / v2.0 | 11 / 10 | win log loss 0.614 / 0.624; accuracy 0.818 / 0.800 |
| NFL games | v1.0 | 1 | one game |
| NBA player play probability | v2.0 | 158 | log loss 0.106, accuracy 0.968 |
| NBA player stats (80% interval coverage, n=153) | v2.0 | 153 | points 0.78, rebounds 0.88, assists 0.88, threes made 0.90, minutes 0.85 |
Tennis, MLB and the new football (312 records) and basketball v2.1 forecasts have no scored outcomes yet. The quantile scorer was corrected on 2026-12-15 (unequal levels were weighted equally); CRPS for quantile targets is not comparable with earlier numbers.

## 3. Improvements over Phase I
- Prospective: player distributions (NBA 53 players in two games, NFL 296), team forecasts labelled with component audit status, per-horizon scoring, automated daily cycle (6 slots) with an immutable ledger and anchors.
- Rigor: 10 Phase I audit defects fixed with regression tests; the quantile scorer defect found by this audit fixed; plugins now read audit status at forecast time (ledger text is permanent).
- Terminal: Upcoming, Player Distributions, Operations, prospective performance; checked against real ledger data.

## 4. Individual player forecasting (historical, audited)
- NBA participation (BB-E09): Replicated, but about a third of the claimed size against a fair baseline (-0.0233 log loss versus -0.0710 claimed). Rebounds, threes made, three attempts, minutes: Replicated, narrow. Points, assists, points+rebounds+assists: Inconclusive (below pre-registered minimum).
- NFL players (E12-E19): six Replicated against the auditor's own-history challenger; two QB/injury experiments Inconclusive.
- MLB: pitcher strikeouts CRPS 1.2416 to 1.2170 (Replicated; gain is mostly workload and lineup). Batter-level and base-out gains are tiny (0.1-0.3% of CRPS) and mostly Inconclusive.

## 5. Strongest independently checked discovery
**NBA player participation using the official injury report plus teammate absences (BB-E09): Replicated.** The auditor's own re-implementation reproduced the gain (-0.0667 against the lab's baseline). It is not Validated: seasons seen, and the model is applied about 20 hours before tip although trained on the report one hour before (flagged on every record).

## 6. Most promising preliminary result
Roster-aware NBA margin and win forecasts (BB-E17/E18): -0.0064 log loss and -0.113 margin CRPS against injury-adjusted comparators (Replicated, retrospective only). The prospective test starts now. Second: MLB pitcher strikeouts (E08).

## 7. Most important negative results
- Tennis: the state-space serve/return model gives no winner gain (Rejected, below the 0.002 minimum); the deciding-set model and tuned weighted Elo (REP-E24) also vanish under fair baselines. Tennis publishes only the baseline winner model.
- Methodological: several apparent gains were baseline weakness. The lab and auditor now disagree on size by 2-3x in basketball; this is the reason the briefing quotes audited numbers.
- Public-information signals: late NBA news and expected NFL QB changes: no detectable gain (intervals include 0). Forecast wind for NFL totals (-0.078 CRPS in the auditor's code) fails multiplicity control and was worse in 2024: Inconclusive.

## 8. Academic replications (14 written up)
Reproduced: LIT-016, 027, 033, 052, 055, A02, B01, B02, 008 (simulation; sport part partial). Partial: LIT-007, 019, 067, 069, A01. The auditor re-read the sources and matched headline original numbers for 13 of 14; LIT-067's table could not be decoded. Forecast value: back-to-back indicator, shrunk batting rates and a tuned Elo K are worth using; hot hand, NFL bye, jet lag and weighted Elo add nothing. See `research/replications/SUMMARY.md`.

## 9. Alternative intelligence
- Monid: $0 endpoints only; the $1 balance is unspent; no paid credits consumed. The reporter-post trial (~$3-15, cap $20) is proposed in `research/reports/monid_inventory.md` and **needs your authorisation**.
- Collected an archive (injury reports, lineups, depth charts, transactions, weather) for future tests; every snapshot is timestamped and manifested.
- No source delivered an audited gain. X scrapers were not used (terms).

## 10. Limitations
- No clean holdout: every retrospective test season was seen before; verdicts cap at Replicated.
- No version control existed while experiments ran, so pre-registration order rests on file times. The MLB suspended-game leakage (36 of 27,619 games) remains unfixed in the lab's own check; the auditor's exclusion bound shows the results survive (e.g. E08 -0.0246 to -0.0238).
- NBA player forecasts carry a report-horizon mismatch; NFL starting-QB data is carried forward rather than announced; NFL baseline half-lives sit at the edge of the tuning grid.
- Not done: Phase II mathematics expansion, NCAAM Phase II, lineup/RAPM, MLB prospective plugin (off-season).
- Scheduler: runs only while the Mac is awake and logged in; asleep gives one catch-up on wake; powered off or offline loses the slot (nothing is invented).
- Data terms for you to decide: NBA.com data is non-commercial and bars gambling use; Open-Meteo free tier is non-commercial; ESPN's JSON API is undocumented and espn.com robots.txt blocks AI agents.

## 11. Incidents
- A command that would have deleted a real raw data file (to test protection) was denied by the permission system; I dropped it and tested on temp files.
- One out-of-scope WTA 125 tennis forecast (seq 347, p=0.06 versus Elo 0.35) was recorded from an in-development plugin; it stays in the ledger and will be scored (`research/PROSPECTIVE_NOTES.md`).
- Phase II was interrupted once by a usage limit and resumed; no work was lost or fabricated.

## 12. Recommended next priorities
1. Let the ledger accumulate; review per-model results only at a few hundred outcomes each.
2. Close the audit follow-ups in NEXT_ACTIONS.md; then build the missing mathematics expansion against absence-aware baselines.
3. Decide on the data-terms questions and the Monid trial; decide whether to keep the LaunchAgent (`uv run python ops/schedule.py uninstall` removes it).
4. Add NCAAM player research and an MLB prospective plugin before opening day.
