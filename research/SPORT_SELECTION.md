# Sport selection memo: which single sport should APEX specialise in? (2026-12-16)

Author: independent scientific auditor. Basis: EXISTING results only (audits Phase I-IV, MODEL_DESIGNATIONS, phase3/phase4 reports, data_source_review, phase4_data_sources, holdout_inventory, DATA_SOURCES, PROTOCOL_HOLDOUT section 4, PROSPECTIVE_MODELS, ops/source_policy.json, ledger summary). No new modelling, no network, no git, no ledger writes. Nothing here is betting advice, and no number below is new evidence: I copied audited figures and marked my own arithmetic "(my arithmetic)". Data-licence readings are the project's good-faith reading of public terms, **not legal advice**. Today is 2026-12-16.

## 0. Recommendation in short
- **Primary: NBA, as a gated choice.** It has the most independent events per week, the largest measurable and well-audited information effect (official injury reports), and a season running to April/June. Gate: a cleared, authorised source of **NBA outcomes (final scores and player box scores/minutes)** must exist. Today none does.
- **Fallback: NFL**, chosen if the gate is not passed by a founder-set date (suggest 2027-01-15). NFL is the only candidate whose outcomes, injuries, depth charts and weather are all cleared now, but its season ends early Feb and the audits found little left to gain.
- Honest uncertainty: no model in any sport is prospectively validated (ledger has 11 scored NBA games on 1 date, 26 NCAAM games on 2 dates, 1 scored NFL game). The choice rests on power and data access, not on proven skill.

## 1. Evidence table by criterion

### 1a. Authorised historical data on disk, licence, untouched eras
| Sport | On disk | Licence status | Untouched eras (holdout_inventory) |
|---|---|---|---|
| NBA | ESPN-derived team box 2002-2027, player box 2004-2027 (24 files), schedules 2002-27; official injury reports 2019-2027 (stats-injury parquet) plus 18 PDFs Dec 2026; ~536 MB raw | ESPN-derived history: ESPN paused, sportsdataverse mirror "NOT cleared by default"; copies kept as history. NBA.com PDFs: AMBIG-leaning-OK, private non-commercial, no gambling use, never publish raw/player-level | Team level only: 2001-02, 2002-03 (1,260 / 1,277 games). **No** untouched player-level or injury seasons (pre-2015 player box and pre-2018 injury reports do not exist) |
| NFL | nflverse games, PBP 2006+, injuries, depth, rosters, snaps; ~896 MB | nflverse labelled CC BY 4.0 (label only; upstream NFL terms unstated): OK private research, aggregates with attribution | Team games 1999-2005 (1,845 games, already in games.csv); player stats 1999-2005 not downloaded (~5 MB), PBP ~90 MB not downloaded. Two L1 looks already spent (2000-02 margins, 2008-11 box scores) |
| NCAAM | ESPN-derived team box 2003-2027; ~325 MB | Same ESPN-derived concern; ncaa.com terms unreadable | 2005-06 to 2009-10 (4,366-5,748 games per season); no player level at all |
| Tennis | TML + Sackmann mirror, ~289 MB | TML personal/educational/non-commercial OK; Sackmann CC BY-NC-SA | ATP/WTA 1991-99 (spent partly: 1996-99 look TEN-E25), Challenger/Futures unseen |
| MLB | Retrosheet events 2015-26 (+2005, 2011-14), Statcast, ~1.3 GB | Retrosheet free with notice; statsapi.mlb.com terms not read | 1990-99 game logs (21,511 games), no event level for that era |
All sports: every retrospective test season (2022-27) is seen (L0). Nothing is or can be Validated retrospectively (audits Phase II-IV). Only L2 prospective counts.

### 1b. Reliable prospective data after the ESPN pause (cleared sources only; ops/source_policy.json pauses espn.com, espncdn.com)
| Sport | Schedule/outcomes | Athlete info | Verdict |
|---|---|---|---|
| NBA | TheSportsDB free key: scores accurate (18/18 joined, 0 mismatches) but **40% coverage** (cap 3 events/day, 429 after ~15 requests; "development and testing" tier, AMBIG). cdn.nba.com 403 (closed door, not retried). stats.nba.com closed. sportsdataverse/hoopR not cleared. **Player box scores/minutes: none.** | Official NBA injury PDFs, timestamped, parser parity 408/408 rows, 0 status mismatches (AMBIG-leaning-OK). Lineups: none | **Inputs yes, outcomes no.** Prospective NBA player and team outcome scoring is impossible without a new cleared outcome source |
| NFL | nflverse games.csv: 31/31 joined to ESPN, 0 score mismatches | nflverse injuries (weekly, practice + game status, no publish time), depth charts (`dt`), rosters, snaps; Open-Meteo forecast archive with issue time (24 games archived) | **Fully cleared** (licence caveats: nflverse upstream, Open-Meteo storage not addressed) |
| NCAAM | None cleared | None | **No prospective scoring**; shadow ncaam-v3.0-kf cannot be resolved |
| Tennis | Results: TML OK, day-lagged, tour level only. Fixtures/draws: none cleared | Rank/points only | Results yes, **no pre-match fixtures**, so no new forecasts; parity untested (deferred to Jan 2027) |
| MLB | statsapi.mlb.com not read/cleared in phase4; Retrosheet is historical, season-lagged | none confirmed | Unresolved; nothing live (off-season) |

### 1c. Acquisition cost (free vs. needs founder decision)
| Sport | Cost / action to reach full prospective scoring |
|---|---|
| NBA | Needs a **founder decision**: (i) written permission request to NBA.com (not yet sent), (ii) paid TheSportsDB Premium (lifts the 3/day cap; **not purchased**, price not checked, no spending allowed), (iii) decide whether reading already-published sportsdataverse GitHub releases is acceptable (ESPN-derived), (iv) licensed paid feed. No free fully-cleared route is known. Player box scores are the hardest: no candidate besides (i)/(iii)/(iv) |
| NFL | $0, code exists (`labs/football/phase4/sources/nflverse.py`, tests pass) |
| NCAAM | Unresolved; no candidate |
| Tennis | Results free; fixtures none; ATP/WTA terms prohibit scraping |
| MLB | Unknown (terms unread); historical data free |

### 1d. Event frequency and independent events
Independent unit = game (clusters by game) or slate date (PROTOCOL_HOLDOUT). Per-season figures marked (my arithmetic) are rough.
| Sport | Games per week in season | Games per season | Distinct dates per season | Today's status (2026-12-16) | Remaining |
|---|---|---|---|---|---|
| NBA | ~49 (1,230 / ~25 weeks) (my arithmetic) | 1,230 regular + ≤105 playoff | ~165-175 (my arithmetic) | Mid-season, ~8 weeks played | ~17 weeks, ~840 games (my arithmetic) + playoffs to ~June |
| NFL | ~16 | 272 + 13 playoff | ~55-60 (Thu/Sun/Mon + playoffs) (my arithmetic) | Week 15 | 4 regular weeks (~60 games) + playoffs, ends early Feb; then dormant to ~Sep |
| NCAAM | ~330-380 (5,700 / ~15 weeks) (my arithmetic) | ~5,700 D1 games (2008-10 box counts 5,639-5,748) | ~130 | In season | ~15 weeks to early April |
| Tennis | tour-level ~50-60/tour/week average, bursty (n_test 8,786 ATP /3 yrs ≈ 2,900/yr) (my arithmetic) | ~2,600-2,900 per tour | tournament-weeks, ~40 per tour | Off-season; starts early Jan | Whole 2027 season ahead, but no cleared fixtures |
| MLB | ~85 | ~2,430 | ~180 | Off-season to ~Mar 26 | 100 days of nothing |

### 1e. Historical performance vs STRONG benchmarks (audited; widest-cluster CIs; negative = better; never raw accuracy)
| Sport | Best audited gains over a strong benchmark | Status |
|---|---|---|
| NBA | Participation BB-E19 -0.0129 [-0.0142,-0.0115] vs Phase II xgb; vs auditor's own boosted baseline without EB only **-0.0020** [-0.0024,-0.0015]; Replicated (a feature-engineering gain). Team win BB-E17 -0.0064 over injury adjustment (Replicated); margin BB-E18 -0.113 CRPS over context (Replicated); BB-E08 injury win -0.0057 (Replicated; INT-E03 half as large vs Elo). Margin BB-E02 -0.088 CRPS and total BB-E03: **Validated against their stated Phase I baselines only** (retrospective, seen seasons). Player stats: rebounds, 3PM, 3PA, minutes Replicated but "narrow"; points -0.028 vs min 0.03, assists, PRA Inconclusive; Phase III structured points -0.0159 (min 0.02) Inconclusive; RAPM/lineup Inconclusive or worse than tuned WOWY | 0 Validated by the stricter Phase III/IV standard; several Replicated, narrow |
| NFL | Win: NFL-E02 Replicated but fails Holm; QB-aware NFL-E04 -0.0096 but only -0.0030 (ns) using previous-game starter, i.e. announced-starter knowledge; margin NFL-E05 -0.725 CRPS over constant, only **-0.125** over Elo-linear (below 0.20 threshold). Player models E12, E14-E20 Replicated (vs tuned baselines, e.g. E12 -0.600 vs own-history). Phase III/IV: structural simulator Rejected on 6 of 7 stats (+0.003 to +0.113 worse than context baseline), E47 pass attempts Inconclusive and Phase II still better by 0.0228; context vs tuned -0.39% (min 1%); opponent adjustment -0.07% (min 0.5%). Real but non-win-probability gains: copula vs independence -0.306 nats (Replicated, 4 of 5 L1 pairs; partly mechanical), key-number reweight -0.167 log score (Replicated; recalibration, changes win probability by +0.0002 and CRPS 0.18%) | 0 Validated beyond Phase I; remaining positives are mostly recalibration/dependence |
| NCAAM | kf vs tuned Elo -0.0075 [-0.0094,-0.0057], vs Phase I logit **-0.0011 [-0.0023,+0.0001]** (Inconclusive, below 0.002); out-of-era 2008-10 vs Elo -0.0087, vs logit -0.0029 (Replicated with caveats, kf worse calibrated there) | BB-E06/E07 Validated vs weak baselines (Phase I) |
| Tennis | ATP logit vs Elo TEN-E01 -0.0175 vs stronger Elo (Validated, smaller than the lab's -0.0244); dynamic filter vs converged Elo -0.0035 to -0.0039 (Inconclusive after Holm 0.13/0.08); out-of-era ATP 1996-99 -0.0046 (Replicated); WTA out-of-era null; nothing in the stack, totals or sets | Mostly Inconclusive |
| MLB | PA model -0.0025 vs log5 (equals Phase II); starter -0.0011 to -0.0016 (CI includes 0); Phase IV simulator vs logistic with starter +0.0020 (Rejected, gain excluded); starter + lineup information worth ~0.002 nats (0.3%) | Replicated items small (E20/E21/E24); simulator Rejected |

### 1f. Calibration (as tabulated in audits; prospective sample sizes are tiny)
| Sport | Retrospective | Prospective ledger (not informative at these n) |
|---|---|---|
| NBA | E19 participation ECE 0.0047 (Phase II 0.0069); player-stat PIT within 0.012 of uniform except points tails (0.107/0.105 outer deciles); points mean under-predicted 0.9% | nba-v2.0 p_play ECE 0.0059 on 175 records / 11 games / 1 date; win ECE 0.297 on 11 games (noise) |
| NFL | No ECE found in the audits I read; marginal PIT KS 0.010-0.052 for player stats; Gaussian margin is lattice-blind (key-number reweight fixes it) | 1 scored game |
| NCAAM | kf win ECE 0.0073 vs logit 0.0131; kf holdout ECE 0.018 (home wins ~2 points above prediction); 80% margin interval covers 0.788 | ncaam-v2.0: 26 games, 2 dates; win ECE 0.103 (noise) |
| Tennis, MLB | Not tabulated in the audits read; MLB simulator over-predicts extra innings (10.1% vs 8.7%) and is underdispersed in totals (17.8 vs 20.1 on validation) | none scored |

### 1g. Where the audits found signal (potential for meaningful improvement)
- **NBA:** concentrated in athlete availability. BB-E59 (test 2025-27, 104k rows, date-cluster bootstrap, Holm m=10; *seen seasons, author status Preliminary, not audited*): removing own final-hour report status costs **+0.1434** log loss [0.138,0.148]; role history **+0.0049**; teammate vacated minutes +0.0028; EB +0.0018 (below its 0.005 minimum); rest +0.0016; workload/opponent/blowout ≈ 0. Own report ≈ 97% of recoverable information. Horizon: 1 h 0.2198, 3 h 0.2394, 6 h 0.2608, 12 h 0.2875, 24 h 0.2964; waiting 24 h to 1 h is worth 0.077. Remaining loss is irreducible-ish: unlisted players are 86% of the loss, Questionable is a coin flip (play rate 0.52; loss 0.602 vs entropy 0.693, floor ~0.593). Minutes: who else is out (+0.079) and role history (+0.111) matter, model class 0.094 (3%). So the "big" signal is a *data timing* effect (one report), the learnable remainder is small.
- **NFL:** role information +0.34 to +0.47% of CRPS on targets/receptions/rec yds (removal), 2-3% by shuffle; script, weather, QB, status, absence, rest ≤ 0.4% each; oracle realised margin/total adds 0.4-3.5% (not forecastable). Gains left: dependence/recalibration (copula, key numbers), not better game or player models. Observed weather itself worth 0-0.18%.
- **NCAAM:** conference prior (+0.0069 when removed) and non-conference/early-season games; no player data.
- **Tennis:** time evolution (+0.014 to +0.017) and hierarchy (+0.005 to +0.006) are load-bearing but already in production-like filters; surfaces +0.002-0.003.
- **MLB:** starter + lineup ≈ 0.002 nats; little left.

### 1h. Athlete-level information: availability, timing and value
| Sport | Source and timing | Cleared? | Value (audited) |
|---|---|---|---|
| NBA | Official injury report, up to hourly, timestamped PDFs; ~97-98% of games have a submitted report at T-1h, 74-78% at T-24h; retrospective archive 2019+; live snapshot archive only since 2026-12-04/14 (16 parquet snapshots, 18 PDFs, 0 snapshot-era games scored) | AMBIG-leaning-OK (private, no raw/player-level publication, never with betting lines) | Largest of any sport: +0.1434 participation log loss; BB-E08/INT-E03 team win -0.0057/-0.0071. Timing caveat: retrospective report times cannot prove publication times (Phase I); only prospective archiving can |
| NFL | Weekly injury report (practice + game status; no publish timestamp), depth charts with `dt`, rosters | OK (nflverse) | Small: injury win INT-E01 -0.0031 [-0.0071,+0.0007] once QB is in the baseline; margin gain in 1 of 3 seasons; role +0.4%; snapshot timing "cannot be answered from stored data" |
| NCAAM | None | n/a | none |
| Tennis | none beyond rank/points | n/a | none |
| MLB | probable starter/lineups (retrospective actual starters used); lineup source unresolved | not cleared | ~0.002 nats |

### 1i. Value of additional public information
NBA: highest but already harvested by the existing report features; the next increments are the *earliest-possible* report (horizon), teammates' vacancies and lineup confirmation (lineup source closed: stats.nba.com 404, cdn 403). NFL: audited sources (weather, QB, status, script) each ≤ 0.4%; additional news/transactions have no cleared source (ESPN paused). Others: no cleared additional information source.

### 1j. Time to accumulate prospective evidence (PROTOCOL_HOLDOUT table and audit power analyses; weeks are my arithmetic)
| Sport / claim | Events needed | At current pace |
|---|---|---|
| NBA participation BB-E19 (retrospective gain 0.0129 → ~60 games; EB-free gain 0.005 → ~385 games; sd 0.035 per game) | 60-385 games | **~1-8 weeks** of NBA play (49 games/week), needs player box scores |
| NBA participation horizon tests (BB-E59 hook): 385 completed games per offset | 385 per offset | ~8 weeks, needs outcomes + continuous archive |
| NBA gross-failure/calibration of game forecasts | 100-400 games | 2-8 weeks, needs outcomes (TSDB's 3/day cap would take ~5-20 weeks to reach 100-400 games, my arithmetic) |
| NBA team win, injury-aware vs base (BB-E17), delta 0.003 | 6,601 games (alpha 0.05), 11,196 (Holm) | 5.4 / 9.1 seasons |
| NBA team win, roster-aware | 22,888 / 38,819 | 19 / 32 seasons |
| NFL win log loss MDE ~0.012 | 1,340 games | ~4.7 seasons (a single season detects ~0.027) |
| NFL win, Elo variants delta 0.005 | 7,495 / 12,711 | 28 / 47 seasons |
| NCAAM kf vs logit delta 0.002 | ~14,800 games | ~2.6 seasons (~39 weeks of play, my arithmetic); vs Elo ~2,700 games ≈ 0.5 season |
| Tennis winner TEN-E01 delta 0.005 | 16,609 / 28,169 | ~10 / 17 tour seasons |
| MLB win logit vs Elo delta 0.002 | 11,665 / 19,784 | 4.8 / 8.1 seasons |
Rule from the protocol: win-probability gains of 0.002-0.01 cannot be confirmed within a season in any sport. Prospective evidence helps with calibration, gross failure and larger-effect targets (participation, minutes, quantiles, dependence). NBA is the only sport with a large-effect target that can be resolved in weeks.

### 1k. Computational requirements
| Sport | Notes |
|---|---|
| NBA | Participation fits are heavy (BB-E59: 66 test fits, ~620 validation fits; BB-E60 fits took 15-50 min each under load; chain killed); production run ~10 min per slate; weekly refit of xgb. Run via `apex.resources` with n_jobs caps |
| NFL | Structural simulation ~1.5 min/season; 1,182 tuning evaluations for the ctx baseline; modest |
| NCAAM | Filter replay light; 360+ tuning trials |
| Tennis | 220-evaluation searches per variant, ~2,600 evaluations total; light |
| MLB | 3,000 sims x 7,280 games; moderate |
None is a binding constraint on a single local machine; heavy NBA jobs need scheduling.

## 2. Summary scoring (qualitative; my judgement, not a computed score)
| Criterion | NBA | NFL | NCAAM | Tennis | MLB |
|---|---|---|---|---|---|
| Prospective outcomes cleared | **No** (40% games, 0% players) | **Yes** | No | Results only | Unresolved |
| Prospective athlete info cleared | Yes (AMBIG) | Yes | No | No | No |
| Independent events per week | High (49) | Low (16) | Highest (~350) but uncleared | Medium | High (off-season) |
| Season status now | Mid-season, 17+ weeks | 4 weeks + playoffs | In season | Off | Off |
| Size of audited athlete-level effect | Large (one report), small remainder | Small | n/a | n/a | Small |
| Time to resolve a meaningful claim | Weeks (participation) | Years (win), seasons | Seasons | Seasons | Seasons |
| Open headroom from audits | Moderate | Low (structural rejected) | Low | Low | Low |

## 3. Recommendation
**Primary sport: NBA, conditional on obtaining a cleared, authorised NBA outcome source.**

Reasoning
1. It is the only sport where a prospectively resolvable, large-effect question exists (participation given the official report; 60-385 games ≈ 1-8 weeks) and where the audited information value (+0.143) is concentrated in a data source that is archived with timestamps and passed parity.
2. Event volume (49 games/week, ~170 dates, season through April/June) lets calibration and gross-failure monitoring run within weeks; NFL offers 4 weeks plus playoffs and then nothing until about September.
3. NFL's audited headroom is thin: structural simulators did not beat a context baseline, role information is 0.3-0.5%, remaining positives are recalibration and dependence. It is a safe data story but a poor research-return story.

Main risk (blocker)
- **NBA outcomes.** Prospective NBA player and team outcome scoring is impossible without a cleared source of final scores and box scores. Today: cdn.nba.com 403, ESPN paused, sportsdataverse/hoopR not cleared, TheSportsDB free tier gives ~40% of games and no player data. Without it every NBA record stays unscored, participation tests cannot start, and the 574 + 324 forecast rows already in the ledger (nba-v2.1, nba-v3.0-pplay-shadow) cannot be resolved.
- Secondary risks: NBA.com terms ambiguity (injury statuses as "statistics", gambling bar); the prospective injury archive is only ~12 days old, so report timing claims rest on retrospective reports; BB-E59 numbers are seen-seasons and unaudited; no model is prospectively validated.

Gate and fallback
- Pass the gate if the founder (a) approves a written permission request to NBA.com and receives a usable outcome feed, or (b) approves a paid source (not purchased; not mine to approve), or (c) explicitly accepts reading the already-published sportsdataverse releases (ESPN-derived). Any of these must be documented in `DATA_SOURCES.md` and `ops/source_policy.json` before collection.
- **Choose NFL as fallback if** no cleared NBA outcome source exists by the founder's deadline (suggested 2027-01-15), or if NBA.com refuses/withholds permission. NFL is fully cleared and can start weekly scoring immediately, but plan on (i) 4 regular weeks plus playoffs this season, (ii) a long dormant stretch from February, (iii) conclusions limited to calibration and gross failure.
- A partial path exists (TheSportsDB at 3 games/day, ~490 games/season at most, my arithmetic) for NBA *team* calibration monitoring only; it cannot test participation or any player model and its AMBIG terms are unresolved.
- NCAAM, tennis and MLB are not recommended as primary: NCAAM has no cleared source; tennis has no cleared fixtures and needs ~10 seasons; MLB is off-season with small audited effects.

## 4. What a specialised NBA program would stop or pause (recommendations; nothing has been changed)
- **Collection:** pause tennis (TML results, fixtures) and NCAAM collection; keep NFL on low-cost passive archive only (nflverse injuries/depth/games, Open-Meteo forecast archive every ~3 h) because timestamped snapshots cannot be reconstructed later; no NFL or MLB modelling. Keep NBA injury PDFs plus parquet at hourly cadence and tipoffs (horizon test needs T-24/12/6/3/1 h).
- **Plugins/schedulers:** disable or idle `labs/tennis/prospective.py` (no fixtures), NCAAM plugin and `ncaam-v3.0-kf` shadow (no outcome source), MLB freeze/prep for opening day 2027 (defer to ~March), intelligence NFL injury/depth/transactions plugin (reduce to archive), and Phase IV tennis parity (January). Keep `apex.reconcile` NFL block (nflverse) so 315 nfl-v2.0 rows still resolve cheaply. Do not edit `artifacts/ledger/`; existing records stay as is.
- **Research:** park Phase IV NFL player work (audited, no further target), BB-E60/E62/E63/E64 test runs stay NBA-priority, tennis Phase III/IV ablations and MLB simulator are closed.
- **If NFL is chosen instead:** pause NBA/NCAAM plugins and shadows (nba-v2.1, nba-v3.0-pplay-shadow, ncaam) except passive archiving of NBA injury reports; the NBA 49 games/week events would go unscored.

## 5. Limitations of this memo
- Figures are copied from audits and reports; I did not re-run models. BB-E59 (NBA player information ablation) has author status Preliminary and has not been independently replicated.
- Season-length and week conversions are my arithmetic from the stated game counts and a typical calendar; real calendars vary.
- Data-licence readings are good-faith, not legal advice; TheSportsDB coverage (40%) comes from a 10-day window (12-05..12-14).
- Calibration for NFL, tennis and MLB was not tabulated in the audits I read; I did not compute it.
