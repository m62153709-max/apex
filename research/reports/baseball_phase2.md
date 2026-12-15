# MLB lab report, Phase II (2026-12-15)

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at 20 Sunset Rd., Newark, DE 19711.

Pre-registration: `research/reports/baseball_phase2_prereg.md`. Code and 2027 procedure: `labs/baseball/phase2/`. All experiments are **unaudited**; authors' statuses only. Train 2016-2021, validation 2022-2023, test 2024-2026 (E18: map 2024, test 2025-2026). **The test seasons were already seen in Phase I.** Negative differences are better; intervals are date-clustered paired bootstrap. No multiplicity adjustment across 12 experiments.

## Primary results

| id | experiment | n test | loss | baseline | baseline loss | primary | primary loss | primary - baseline [95% CI] | status |
|---|---|---|---|---|---|---|---|---|---|
| MLB-E08 | Starting pitcher strikeouts: workload x matchup distribution | 14574 | crps | rate_x_bf | 1.24158 | multinom_lineup | 1.21702 | -0.02456 [-0.03053, -0.01827] | Preliminary |
| MLB-E09 | Batter hits per game (pre-lineup, unconditional) | 213173 | crps | log5 | 0.33205 | multinom | 0.33168 | -0.00038 [-0.00049, -0.00026] | Inconclusive |
| MLB-E10 | Batter walks per game (pre-lineup, unconditional) | 213173 | crps | log5 | 0.16611 | multinom | 0.16588 | -0.00024 [-0.00032, -0.00015] | Inconclusive |
| MLB-E11 | Batter tb per game (pre-lineup, unconditional) | 213173 | crps | log5 | 0.60885 | multinom | 0.60821 | -0.00065 [-0.00087, -0.00041] | Inconclusive |
| MLB-E12 | Batter hits per game (actual lineup) | 131166 | crps | log5 | 0.45264 | multinom | 0.45176 | -0.00088 [-0.00109, -0.00066] | Inconclusive |
| MLB-E13 | Batter walks per game (actual lineup) | 131166 | crps | log5 | 0.2474 | multinom | 0.24682 | -0.00059 [-0.00075, -0.00042] | Preliminary |
| MLB-E14 | Batter tb per game (actual lineup) | 131166 | crps | log5 | 0.87047 | multinom | 0.86911 | -0.00137 [-0.00179, -0.00093] | Inconclusive |
| MLB-E15 | PA outcome (K, BB, 1B, 2B, 3B, HR, out): hierarchical log5 vs multinomial with Statcast quality | 549224 | log_score | log5 | 1.41223 | multinom | 1.41 | -0.00223 [-0.00247, -0.00199] | Preliminary |
| MLB-E16 | Home win: value of the announced starter over a rotation-aware baseline | 7280 | log_loss | no_announcement | 0.68105 | with_starter | 0.67893 | -0.00212 [-0.00347, -0.00079] | Preliminary |
| MLB-E17 | Team runs: value of the opposing announced starter over a rotation-aware baseline | 14560 | crps | negbin_no_announcement | 1.71252 | negbin_with_starter | 1.70678 | -0.00574 [-0.00805, -0.00353] | Preliminary |
| MLB-E18 | Team runs: day-ahead forecast weather versus observed weather | 9708 | crps | none | 1.729 | forecast | 1.72622 | -0.00277 [-0.00435, -0.00121] | Preliminary |
| MLB-E19 | Team hits: correlated game simulation vs independent player distributions (actual lineup) | 14574 | crps | independent | 1.88436 | simulation | 1.85543 | -0.02892 [-0.03277, -0.02517] | Preliminary |

Primary minus baseline by season:

- MLB-E08: 2024 -0.02159, 2025 -0.02404, 2026 -0.02805
- MLB-E09: 2024 -0.00052, 2025 -0.00037, 2026 -0.00025
- MLB-E10: 2024 -0.00039, 2025 -0.00026, 2026 -0.00006
- MLB-E11: 2024 -0.00102, 2025 -0.00044, 2026 -0.00048
- MLB-E12: 2024 -0.00118, 2025 -0.00087, 2026 -0.00059
- MLB-E13: 2024 -0.00083, 2025 -0.00050, 2026 -0.00043
- MLB-E14: 2024 -0.00213, 2025 -0.00109, 2026 -0.00088
- MLB-E15: 2024 -0.00246, 2025 -0.00200, 2026 -0.00223
- MLB-E16: 2024 -0.00281, 2025 -0.00079, 2026 -0.00276
- MLB-E17: 2024 -0.00739, 2025 -0.00459, 2026 -0.00524
- MLB-E18: 2025 -0.00238, 2026 -0.00316
- MLB-E19: 2024 -0.02613, 2025 -0.03094, 2026 -0.02970

## All models (test)

### MLB-E08: Starting pitcher strikeouts: workload x matchup distribution

conditional on starting (actual starter stands in for announced probable)

Train 26,081, val 9,719, test 14,574.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| rate_x_bf | 1.24158 | 2.19246 | 0.21748 | 0.85591 | 0.96933 |
| rate_x_mlbf | 1.23093 | 2.18321 | 0.17827 | 0.85666 | 0.96905 |
| log5_lineup | 1.21944 | 2.17445 | 0.08767 | 0.85673 | 0.96851 |
| multinom_lineup | 1.21702 | 2.17254 | -0.10550 | 0.86318 | 0.97173 |
| multinom_lineup_ewmabf | 1.22248 | 2.17715 | -0.06482 | 0.86757 | 0.97372 |
| multinom_no_statcast | 1.21954 | 2.17433 | -0.07064 | 0.86291 | 0.97194 |
| gbm_lineup | 1.21757 | 2.17268 | 0.03590 | 0.86730 | 0.97331 |
| multinom_actual_lineup | 1.21049 | 2.16731 | -0.07212 | 0.86737 | 0.97249 |

### MLB-E09: Batter hits per game (pre-lineup, unconditional)

pre-lineup and unconditional: p(start) from previous games; 0 if absent

Train 989,805, val 143,661, test 213,173.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| log5 | 0.33205 | 0.88903 | 0.00870 | 0.95514 | 0.98953 |
| multinom | 0.33168 | 0.88831 | 0.00773 | 0.95435 | 0.98932 |
| multinom_no_statcast | 0.33186 | 0.88873 | 0.00013 | 0.95401 | 0.98902 |
| gbm | 0.33166 | 0.88825 | 0.00251 | 0.95396 | 0.98897 |
| batter_only | 0.33254 | 0.88989 | 0.01514 | 0.95544 | 0.98997 |
| naive_participation | 0.34359 | 0.91606 | 0.02060 | 0.95281 | 0.98739 |

### MLB-E10: Batter walks per game (pre-lineup, unconditional)

pre-lineup and unconditional: p(start) from previous games; 0 if absent

Train 989,805, val 143,661, test 213,173.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| log5 | 0.16611 | 0.51380 | 0.00245 | 0.96283 | 0.99044 |
| multinom | 0.16588 | 0.51301 | -0.00495 | 0.96094 | 0.98959 |
| multinom_no_statcast | 0.16593 | 0.51320 | 0.00051 | 0.96212 | 0.99020 |
| gbm | 0.16586 | 0.51296 | -0.00227 | 0.96151 | 0.99008 |
| batter_only | 0.16662 | 0.51535 | 0.00375 | 0.96271 | 0.99025 |
| naive_participation | 0.16809 | 0.52256 | -0.00118 | 0.95914 | 0.98971 |

### MLB-E11: Batter tb per game (pre-lineup, unconditional)

pre-lineup and unconditional: p(start) from previous games; 0 if absent

Train 989,805, val 143,661, test 213,173.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| log5 | 0.60885 | 1.16734 | 0.02321 | 0.93519 | 0.98325 |
| multinom | 0.60821 | 1.16648 | 0.02488 | 0.93464 | 0.98299 |
| multinom_no_statcast | 0.60849 | 1.16688 | -0.00017 | 0.93227 | 0.98208 |
| gbm | 0.60814 | 1.16638 | 0.01781 | 0.93486 | 0.98293 |
| batter_only | 0.60979 | 1.16835 | 0.03808 | 0.93659 | 0.98385 |
| naive_participation | 0.62421 | 1.19381 | 0.04483 | 0.93234 | 0.98209 |

### MLB-E12: Batter hits per game (actual lineup)

labelled post-lineup: conditional on starting, actual slot

Train 989,805, val 87,471, test 131,166.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| log5 | 0.45264 | 1.18808 | 0.01913 | 0.95411 | 0.99044 |
| multinom | 0.45176 | 1.18655 | 0.01703 | 0.95419 | 0.98977 |
| multinom_no_statcast | 0.45188 | 1.18691 | 0.00452 | 0.95379 | 0.98955 |
| gbm | 0.45170 | 1.18648 | 0.00908 | 0.95389 | 0.98950 |
| batter_only | 0.45365 | 1.18976 | 0.02983 | 0.95369 | 0.99111 |

### MLB-E13: Batter walks per game (actual lineup)

labelled post-lineup: conditional on starting, actual slot

Train 989,805, val 87,471, test 131,166.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| log5 | 0.24740 | 0.72648 | 0.01162 | 0.95932 | 0.99114 |
| multinom | 0.24682 | 0.72509 | -0.00007 | 0.95879 | 0.98991 |
| multinom_no_statcast | 0.24704 | 0.72564 | 0.00872 | 0.95907 | 0.99082 |
| gbm | 0.24681 | 0.72504 | 0.00429 | 0.95888 | 0.99042 |
| batter_only | 0.24836 | 0.72903 | 0.01263 | 0.95817 | 0.99092 |

### MLB-E14: Batter tb per game (actual lineup)

labelled post-lineup: conditional on starting, actual slot

Train 989,805, val 87,471, test 131,166.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| log5 | 0.87047 | 1.62661 | 0.04806 | 0.93245 | 0.98213 |
| multinom | 0.86911 | 1.62494 | 0.05000 | 0.93199 | 0.98205 |
| multinom_no_statcast | 0.86915 | 1.62529 | 0.00895 | 0.92817 | 0.98053 |
| gbm | 0.86892 | 1.62482 | 0.03993 | 0.93183 | 0.98202 |
| batter_only | 0.87240 | 1.62855 | 0.07268 | 0.93446 | 0.98274 |

### MLB-E15: PA outcome (K, BB, 1B, 2B, 3B, HR, out): hierarchical log5 vs multinomial with Statcast quality



Train 989,805, val 366,156, test 549,224.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| league | 0.76331 | 1.43393 | 0.00728 | 0.92411 | 0.99930 |
| log5 | 0.75853 | 1.41223 | 0.01734 | 0.92849 | 0.99332 |
| multinom | 0.75785 | 1.41000 | 0.02607 | 0.93298 | 0.99330 |
| multinom_no_statcast | 0.75795 | 1.41049 | 0.01486 | 0.92991 | 0.99256 |
| multinom_obs_weather | 0.75776 | 1.40982 | 0.02565 | 0.93293 | 0.99328 |
| gbm | 0.75778 | 1.41000 | 0.01393 | 0.93020 | 0.99342 |

### MLB-E16: Home win: value of the announced starter over a rotation-aware baseline



Train 13,025, val 4,853, test 7,280.

| model | log_loss | brier | accuracy | ece |
|---|--:|--:|--:|--:|
| elo | 0.68151 | 0.24428 | 0.55962 | 0.00968 |
| no_announcement | 0.68105 | 0.24407 | 0.55893 | 0.00980 |
| with_starter | 0.67893 | 0.24305 | 0.56401 | 0.01053 |
| with_phase1_starter | 0.67902 | 0.24310 | 0.55769 | 0.01536 |

### MLB-E17: Team runs: value of the opposing announced starter over a rotation-aware baseline



Train 26,050, val 9,706, test 14,560.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| negbin_no_announcement | 1.71252 | 2.45239 | -0.02049 | 0.84739 | 0.98043 |
| negbin_with_starter | 1.70678 | 2.44924 | -0.04916 | 0.84554 | 0.97940 |

### MLB-E18: Team runs: day-ahead forecast weather versus observed weather



Train 26,050, val 4,852, test 9,708.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| none | 1.72900 | 2.45924 | -0.01413 | 0.84714 | 0.97960 |
| observed | 1.72583 | 2.45742 | -0.01783 | 0.84693 | 0.97940 |
| forecast | 1.72622 | 2.45770 | -0.01577 | 0.84734 | 0.97930 |
| forecast_temp_only | 1.72701 | 2.45813 | -0.02788 | 0.84672 | 0.97888 |
| forecast_raw_uncalibrated | 1.72567 | 2.45732 | -0.02818 | 0.84683 | 0.97899 |

### MLB-E19: Team hits: correlated game simulation vs independent player distributions (actual lineup)

actual lineup

Train 0, val 9,719, test 14,574.

| model | crps | log_score | bias | coverage80 | coverage95 |
|---|--:|--:|--:|--:|--:|
| independent | 1.88436 | 2.68180 | 0.10970 | 0.75278 | 0.90764 |
| independent_shared_effect | 1.86227 | 2.60590 | 0.20803 | 0.82297 | 0.95204 |
| simulation | 1.85543 | 2.63172 | 0.06593 | 0.84911 | 0.96501 |
| simulation_no_effect | 1.85511 | 2.63779 | 0.02877 | 0.83910 | 0.95993 |

Integer central intervals over-cover by construction.

## Secondary comparisons (not pre-registered as primary)

| comparison | difference [95% CI] |
|---|---|
| E08 PA model vs rate with the same workload model | -0.01391 [-0.01856, -0.00891] |
| E08 workload model: boosted vs EWMA batters faced | -0.00546 [-0.00820, -0.00268] |
| E08 PA model vs tuned log5, same lineup and workload | -0.00242 [-0.00556, +0.00093] |
| E08 actual vs projected lineup | -0.00654 [-0.00849, -0.00453] |
| E08 Statcast (with minus without) | -0.00252 [-0.00387, -0.00118] |
| E09 participation model vs last-10 start share (hits) | -0.01191 [-0.01253, -0.01127] |
| E15 Statcast (with minus without), log score | -0.00049 [-0.00062, -0.00035] |
| E15 observed weather added, log score | -0.00019 [-0.00025, -0.00012] |
| E15 gbm vs multinomial, log score | -0.00000 [-0.00015, +0.00014] |
| E16 new starter feature vs Phase I starter features | -0.00009 [-0.00120, +0.00097] |
| E16 Phase I starter features over rotation-aware baseline | -0.00203 [-0.00343, -0.00068] |
| E16 rotation-aware baseline vs Elo alone | -0.00046 [-0.00158, +0.00072] |
| E18 observed weather vs none | -0.00317 [-0.00505, -0.00138] |
| E18 forecast vs observed | +0.00040 [-0.00051, +0.00131] |
| E18 forecast temperature only vs none | -0.00198 [-0.00353, -0.00047] |
| E19 shared game effect on independent slots | -0.02209 [-0.02433, -0.01988] |
| E19 simulation vs independent with shared effect | -0.00684 [-0.00971, -0.00410] |

## Forecast weather

- Outdoor games 2025-2026 (n=4,019): calibrated day-ahead temperature RMSE 4.34 F (corr 0.92); wind-out RMSE 4.51 mph (corr 0.61, scorer sd 5.68).
- Fitted wind slope 0.50 (scorer field wind per mph of 10 m forecast).
- Team-runs CRPS gain: observed 0.00317, forecast 0.00277; retention 0.87.

## Participation

- p(start) model `gbm_d5`; candidates cover 0.983 of actual position-player starts in validation and test.

| split / predictor | n | Brier | log loss |
|---|--:|--:|--:|
| val_model | 143,661 | 0.1388 | 0.4327 |
| val_share_last10 | 143,661 | 0.1767 | 0.5460 |
| test_model | 213,173 | 0.1288 | 0.4060 |
| test_share_last10 | 213,173 | 0.1687 | 0.5235 |

## Hypotheses

| id | status | title | finding |
|---|---|---|---|
| MLB-H15 | Preliminary | Multinomial PA model with Statcast quality beats tuned hierarchical log5 | MLB-E15 -0.00223 [-0.00247, -0.00199] |
| MLB-H16 | Rejected | Batted-ball and pitch quality add value beyond outcome rates | With minus without Statcast, log score -0.00049 [-0.00062, -0.00035]. |
| MLB-H17 | Inconclusive | PA-level model improves pre-lineup batter distributions over tuned rates x expected PA | MLB-E09 -0.00038 [-0.00049, -0.00026]; MLB-E10 -0.00024 [-0.00032, -0.00015]; MLB-E11 -0.00065 [-0.00087, -0.00041] |
| MLB-H18 | Inconclusive | PA-level model improves batter distributions once the lineup is posted | MLB-E12 -0.00088 [-0.00109, -0.00066]; MLB-E13 -0.00059 [-0.00075, -0.00042]; MLB-E14 -0.00137 [-0.00179, -0.00093] |
| MLB-H19 | Preliminary | Lineup-aware matchup model with workload beats shrunk K rate x expected batters faced | MLB-E08 -0.02456 [-0.03053, -0.01827] |
| MLB-H20 | Preliminary | A batters-faced model beats a tuned EWMA workload | -0.00546 [-0.00820, -0.00268] |
| MLB-H21 | Preliminary | Simulating the game improves the team-hit distribution over independent player distributions | MLB-E19 -0.02892 [-0.03277, -0.02517] |
| MLB-H22 | Preliminary | The announced starter adds information over a rotation-aware baseline | MLB-E16 -0.00212 [-0.00347, -0.00079]; MLB-E17 -0.00574 [-0.00805, -0.00353] |
| MLB-H23 | Preliminary | Day-ahead forecast weather retains at least half the value of observed weather in run forecasts | Forecast vs none -0.00277 [-0.00435, -0.00121]; observed vs none -0.00317 [-0.00505, -0.00138]; retention 0.87. |

## Fix-forward of the Phase I `pa.league` back-fill

`labs/baseball/phase2/rates.py` computes trailing league rates from strictly earlier days and shrinks thin or empty windows to a fixed constant; nothing is back-filled. Phase I `pa.py` is unchanged (audited run command), so MLB-E04/E05 keep the minor warm-up defect.
Scrambling all outcomes from 2024-07-01 onward left earlier PA features (max abs difference 0.0), participation candidates (identical: True) unchanged. Workload features identical: False. Team-level features reused from Phase I and the park and weather inputs were not scrambled.

## Leakage check: failed for workload

A direct comparison found 2 of 43,186 rows before the cut with a changed previous-appearance pitch count (BOS, 28 and 30 June 2024), caused by a suspended game resumed in August. Known defect: suspended games are keyed to their original date in workload, participation and team history, so statistics from the later resumption enter as-of features early (36 of 27,619 games; 7 in validation, 8 in test). The workload leakage check fails on this. It was found after the test metrics were computed and was not fixed or rerun; the few affected games make a material effect on the differences unlikely, but that has not been measured.

## Limitations

- Seen test seasons; only 2027 prospective results will be clean.
- Actual starters stand in for announced probables; no injury list, transactions or lineup cards.
- Candidate rule misses returning and newly acquired players until their first start.
- PAs within a game are independent in player distributions; no catcher or umpire.
- E19 conditions on the actual lineup and simulates one side at a time.
- In-season 2027 inputs need an MLB Stats API adapter that does not exist yet.
- No prospective forecasts were recorded (off-season). Not betting advice.

## Next actions

1. Audit E08-E19.
2. Build and verify the Stats API adapter before spring 2027.
3. Archive probables, lineups, injuries and live forecasts with retrieval times.
