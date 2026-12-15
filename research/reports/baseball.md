# MLB lab report (2026-12-13)

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at 20 Sunset Rd., Newark, DE 19711.

Splits and minimum effects: `research/reports/baseball_prereg.md`. All loss numbers below come from `apex.scoring` on saved predictions; paired date-clustered bootstrap intervals; negative is better.

## Data

| dataset | rows | coverage | source |
|---|--:|---|---|
| Game logs | 27,620 | 2015-2026 regular season | Retrosheet |
| Pitching lines | 236,613 | 2015-2026 regular season | Retrosheet |
| Plate appearances (modelled: excl. IBB, sac bunt, interference) | 1,890,461 | 2016-2026 (2015 history only) | Retrosheet |
| Statcast batted balls | 1,256,164 | 2016-2026 | sportsdataverse-data mlb_statcast (Baseball Savant) |
| Schedule and venues | 27,622 | 2015-2026 | MLB Stats API |
| Park dimensions | 1,503 | 2001-2026 | sportsdataverse-data mlb_parks |
| Hourly weather (venue-seasons) | 332 | 2016-2026 | Open-Meteo historical archive |

Cross-check 2026: 2429 of 2429 Retrosheet games matched the MLB Stats API; 2429 of the matched scores agree.

## Probable-starter assumption

Starter features use the pitcher who actually started. This is valid only if that pitcher was announced before the game; late scratches and openers make real pre-game accuracy somewhat worse than reported.

## Experiments (test 2024-2026)

### MLB-E01: Home-team win probability: records, Elo, starter, bullpen, rest, park (Preliminary)

Train 13,025, val 4,853, test 7,280. Baseline `elo`, primary `logit_full`.

| model | log_loss | brier | accuracy | ece | val log_loss | test delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| home_rate | 0.69125 | 0.24905 | 0.53104 | 0.00385 | 0.69174 | +0.00974 [+0.00656, +0.01296] |
| elo | 0.68151 | 0.24428 | 0.55962 | 0.00968 | 0.67686 | baseline |
| prev_record | 0.68445 | 0.24571 | 0.55357 | 0.00862 | 0.68409 | +0.00294 [+0.00053, +0.00539] |
| std_record | 0.68402 | 0.24551 | 0.55563 | 0.00920 | 0.67870 | +0.00251 [+0.00114, +0.00384] |
| elo_sp | 0.67951 | 0.24332 | 0.55879 | 0.01071 | 0.67515 | -0.00200 [-0.00367, -0.00034] |
| logit_full | 0.67892 | 0.24303 | 0.55975 | 0.01043 | 0.67432 | -0.00259 [-0.00418, -0.00094] |
| logit_no_starter | 0.68130 | 0.24418 | 0.55893 | 0.00652 | 0.67683 | -0.00021 [-0.00107, +0.00068] |
| logit_no_bullpen_quality | 0.67898 | 0.24306 | 0.55934 | 0.01306 | 0.67426 | -0.00253 [-0.00410, -0.00098] |
| logit_no_bullpen_workload | 0.67883 | 0.24299 | 0.55755 | 0.01235 | 0.67432 | -0.00268 [-0.00428, -0.00105] |
| logit_no_rest | 0.67898 | 0.24306 | 0.55893 | 0.01095 | 0.67445 | -0.00253 [-0.00411, -0.00091] |
| logit_no_park | 0.67877 | 0.24296 | 0.56003 | 0.01030 | 0.67425 | -0.00274 [-0.00434, -0.00111] |
| gbm_full | 0.68009 | 0.24357 | 0.55810 | 0.01342 | 0.67504 | -0.00142 [-0.00328, +0.00049] |

Primary minus baseline by season: {'2024': -0.00311, '2025': -0.00196, '2026': -0.0027}

### MLB-E02: Team runs: Poisson vs NegBin vs base-out simulation (Preliminary)

Train 26,050, val 9,706, test 14,560. Baseline `poisson`, primary `negbin`.

| model | crps | mae | rmse | coverage80 | val crps | test delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| league_nb | 1.76631 | 2.52240 | 3.18425 | 0.82397 | 1.75968 | -0.01545 [-0.02286, -0.00810] |
| poisson | 1.78176 | 2.46076 | 3.13887 | 0.61951 | 1.76099 | baseline |
| negbin | 1.73442 | 2.46075 | 3.13887 | 0.82287 | 1.71805 | -0.04734 [-0.05131, -0.04343] |
| markov | 1.73387 | 2.46076 | 3.13887 | 0.81648 | 1.71712 | -0.04789 [-0.05163, -0.04425] |
| negbin_no_weather | 1.73822 | 2.46643 | 3.14489 | 0.82143 | 1.72195 | -0.04354 [-0.04789, -0.03930] |
| negbin_no_starter | 1.73916 | 2.46779 | 3.14563 | 0.82370 | 1.72213 | -0.04260 [-0.04695, -0.03819] |
| negbin_no_bullpen | 1.73479 | 2.46176 | 3.13889 | 0.82404 | 1.71807 | -0.04697 [-0.05092, -0.04301] |
| negbin_no_park | 1.73520 | 2.46017 | 3.14027 | 0.82287 | 1.72068 | -0.04656 [-0.05090, -0.04227] |

Primary minus baseline by season: {'2024': -0.0422, '2025': -0.05141, '2026': -0.04842}

### MLB-E03: Game total over 8.5 runs from team run distributions (Preliminary)

Train 13,025, val 4,853, test 7,280. Baseline `poisson`, primary `negbin`.

| model | log_loss | brier | accuracy | ece | val log_loss | test delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| league_nb | 0.69329 | 0.25007 | 0.48956 | 0.01369 | 0.69352 | +0.00017 [-0.00508, +0.00554] |
| poisson | 0.69313 | 0.24951 | 0.54327 | 0.04178 | 0.69069 | baseline |
| negbin | 0.68571 | 0.24631 | 0.54945 | 0.00855 | 0.68487 | -0.00742 [-0.01036, -0.00458] |
| markov | 0.68584 | 0.24637 | 0.54821 | 0.00991 | 0.68465 | -0.00728 [-0.00981, -0.00487] |
| negbin_no_weather | 0.68813 | 0.24751 | 0.53448 | 0.01716 | 0.68756 | -0.00499 [-0.00837, -0.00162] |
| negbin_no_starter | 0.68782 | 0.24734 | 0.54025 | 0.01443 | 0.68590 | -0.00531 [-0.00859, -0.00218] |
| negbin_no_bullpen | 0.68558 | 0.24625 | 0.54739 | 0.01171 | 0.68477 | -0.00754 [-0.01041, -0.00478] |
| negbin_no_park | 0.68682 | 0.24685 | 0.54931 | 0.00783 | 0.68662 | -0.00631 [-0.01009, -0.00273] |

Primary minus baseline by season: {'2024': -0.0084, '2025': -0.00685, '2026': -0.007}

### MLB-E04: Plate-appearance strikeout probability: rates, log5, logistic, boosting (Inconclusive)

Train 980,596, val 364,218, test 545,647. Baseline `log5`, primary `logit`.

| model | log_loss | brier | accuracy | ece | val log_loss | test delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| league | 0.53266 | 0.17415 | 0.77542 | 0.00094 | 0.53557 | +0.01245 [+0.01205, +0.01288] |
| batter | 0.52419 | 0.17132 | 0.77542 | 0.00195 | 0.52722 | +0.00398 [+0.00374, +0.00424] |
| pitcher | 0.52882 | 0.17279 | 0.77542 | 0.00616 | 0.53108 | +0.00862 [+0.00829, +0.00895] |
| log5 | 0.52021 | 0.16990 | 0.77541 | 0.00347 | 0.52248 | baseline |
| log5_hand | 0.52015 | 0.16990 | 0.77540 | 0.00519 | 0.52220 | -0.00005 [-0.00019, +0.00008] |
| logit | 0.51924 | 0.16957 | 0.77542 | 0.00514 | 0.52116 | -0.00096 [-0.00109, -0.00083] |
| logit_no_hand | 0.51962 | 0.16969 | 0.77537 | 0.00530 | 0.52165 | -0.00059 [-0.00069, -0.00048] |
| logit_no_context | 0.51982 | 0.16977 | 0.77543 | 0.00459 | 0.52192 | -0.00038 [-0.00048, -0.00029] |
| gbm | 0.51931 | 0.16958 | 0.77538 | 0.00554 | 0.52130 | -0.00089 [-0.00102, -0.00076] |

Primary minus baseline by season: {'2024': -0.00102, '2025': -0.00083, '2026': -0.00105}

### MLB-E05: Plate-appearance walk probability: rates, log5, logistic, boosting (Preliminary)

Train 980,596, val 364,218, test 545,647. Baseline `log5`, primary `logit`.

| model | log_loss | brier | accuracy | ece | val log_loss | test delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| league | 0.28491 | 0.07572 | 0.91746 | 0.00028 | 0.28268 | +0.00427 [+0.00404, +0.00451] |
| batter | 0.28214 | 0.07530 | 0.91746 | 0.00048 | 0.27964 | +0.00150 [+0.00135, +0.00165] |
| pitcher | 0.28346 | 0.07551 | 0.91746 | 0.00206 | 0.28090 | +0.00282 [+0.00263, +0.00301] |
| log5 | 0.28064 | 0.07508 | 0.91746 | 0.00132 | 0.27781 | baseline |
| log5_hand | 0.28033 | 0.07503 | 0.91746 | 0.00291 | 0.27769 | -0.00031 [-0.00041, -0.00021] |
| logit | 0.28005 | 0.07499 | 0.91746 | 0.00222 | 0.27752 | -0.00059 [-0.00069, -0.00049] |
| logit_no_hand | 0.28051 | 0.07506 | 0.91746 | 0.00213 | 0.27777 | -0.00013 [-0.00020, -0.00006] |
| logit_no_context | 0.28008 | 0.07499 | 0.91746 | 0.00214 | 0.27759 | -0.00056 [-0.00065, -0.00047] |
| gbm | 0.28003 | 0.07498 | 0.91746 | 0.00120 | 0.27756 | -0.00061 [-0.00071, -0.00051] |

Primary minus baseline by season: {'2024': -0.00037, '2025': -0.00053, '2026': -0.00087}

### MLB-E06: Home-run probability from launch data: do air density and wind add value? (Preliminary)

Train 765,113, val 122,752, test 368,299. Baseline `geom`, primary `geom_air_wind`.

| model | log_loss | brier | accuracy | ece | val log_loss | test delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| ev_la | 0.06320 | 0.01982 | 0.97204 | 0.00943 | 0.06182 | +0.01814 [+0.01752, +0.01873] |
| geom | 0.04507 | 0.01405 | 0.98006 | 0.00992 | 0.04317 | baseline |
| geom_temp | 0.04425 | 0.01377 | 0.98038 | 0.00996 | 0.04235 | -0.00082 [-0.00108, -0.00055] |
| geom_air | 0.04432 | 0.01382 | 0.98025 | 0.01004 | 0.04226 | -0.00074 [-0.00100, -0.00049] |
| geom_wind | 0.04475 | 0.01395 | 0.98021 | 0.01017 | 0.04297 | -0.00031 [-0.00046, -0.00017] |
| geom_air_wind | 0.04387 | 0.01367 | 0.98043 | 0.01004 | 0.04196 | -0.00120 [-0.00145, -0.00093] |
| geom_park | 0.04266 | 0.01322 | 0.98129 | 0.00993 | 0.03976 | -0.00241 [-0.00271, -0.00211] |
| geom_park_air_wind | 0.04133 | 0.01280 | 0.98179 | 0.00964 | 0.03881 | -0.00374 [-0.00412, -0.00337] |

Primary minus baseline by season: {'2024': -0.00077, '2025': -0.00142, '2026': -0.0014}

### MLB-E07: Fly-ball distance from launch data: air density and wind (Inconclusive)

Train 163,660, val 28,161, test 84,539. Baseline `geom`, primary `geom_air_wind`.

| model | crps | mae | rmse | coverage80 | val crps | test delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| ev_la | 11.86998 | 16.31292 | 21.65882 | 0.81885 | 11.85428 | +2.34480 [+2.29044, +2.39935] |
| geom | 9.52518 | 13.07630 | 17.51913 | 0.80784 | 9.11194 | baseline |
| geom_temp | 9.33028 | 12.79257 | 17.19730 | 0.81087 | 8.90265 | -0.19489 [-0.23589, -0.15427] |
| geom_air | 9.27612 | 12.70606 | 17.11511 | 0.81003 | 8.82227 | -0.24905 [-0.29042, -0.20889] |
| geom_wind | 9.49883 | 13.05483 | 17.45983 | 0.80751 | 9.08647 | -0.02635 [-0.03718, -0.01567] |
| geom_air_wind | 9.22255 | 12.64305 | 17.01620 | 0.81022 | 8.77644 | -0.30263 [-0.34418, -0.26204] |
| geom_park | 9.45629 | 12.99194 | 17.40031 | 0.80540 | 8.96082 | -0.06889 [-0.08394, -0.05342] |
| geom_park_air_wind | 9.18732 | 12.59494 | 16.94747 | 0.81129 | 8.74871 | -0.33785 [-0.38260, -0.29496] |

Primary minus baseline by season: {'2024': -0.25163, '2025': -0.32863, '2026': -0.32699}

## Run distributions, exact discrete scores (test)

| model | CRPS | log score | interval cov 50/80/95 | randomised-PIT cov 50/80/95 |
|---|--:|--:|---|---|
| league_nb | 1.7315 | 2.4623 | 0.598/0.862/0.981 | 0.489/0.794/0.948 |
| poisson | 1.7657 | 2.6486 | 0.456/0.692/0.867 | 0.351/0.611/0.823 |
| negbin | 1.7058 | 2.4486 | 0.596/0.850/0.981 | 0.487/0.787/0.946 |
| markov | 1.7056 | 2.4477 | 0.597/0.849/0.978 | 0.491/0.790/0.947 |
| negbin_no_weather | 1.7091 | 2.4506 | 0.598/0.850/0.981 | 0.486/0.788/0.947 |
| negbin_no_starter | 1.7100 | 2.4510 | 0.599/0.851/0.981 | 0.486/0.789/0.946 |
| negbin_no_bullpen | 1.7058 | 2.4486 | 0.596/0.850/0.981 | 0.487/0.789/0.947 |
| negbin_no_park | 1.7067 | 2.4490 | 0.598/0.850/0.981 | 0.488/0.789/0.947 |

Central intervals on integers over-cover by construction; use the PIT columns for calibration. The scorer's CRPS/coverage in E02 are Gaussian approximations.

## Weather and physics effect sizes (post-hoc, descriptive)

- Game runs (Poisson GLM, 50,316 team-games 2016-2026): 3.65% per +10 F (se of coefficient 0.00031); 3.07% per +10 mph wind out (se 0.00058).
- Fly-ball distance residual, test block: 2.94 ft per +10 F; -6.29 ft per +0.12 kg/m3 air density; wind along flight 0.205 ft/mph (train 0.050).
- The wind slope on Statcast distance is far smaller than trajectory physics would suggest. Likely causes (not tested): projected rather than observed distance, stadium shielding, and a single scorer wind reading.
- Mean game air density by park ranges from {'Coors Field': 0.9855617219107383, 'Las Vegas Ballpark': 1.0188642275649435, 'Turner Field': 1.119688838897005} to {'Oracle Park': 1.2065294350850424, 'T-Mobile Park': 1.2065664808619116, 'AT&T Park': 1.2088892696424702}.
- HR log loss, geom_air_wind minus geom: Coors +0.00306 [+0.00102, +0.00505]; other parks -0.00135 [-0.00161, -0.00109]. Without park identity the air variables make Coors worse (possible humidor/altitude confounding).

## Hypotheses

| id | status | title | finding |
|---|---|---|---|
| MLB-H01 | Preliminary | Elo beats home-rate and record baselines | Elo vs home rate -0.00974 [-0.01296, -0.00656]; vs previous record -0.00294 [-0.00539, -0.00053]; vs season record -0.00251 [-0.00384, -0.00114]. |
| MLB-H02 | Preliminary | Starting pitcher adds game-level information | logit_full minus ablated model, test log loss -0.00238 [-0.00375, -0.00101]. |
| MLB-H03 | Rejected | Recent bullpen workload lowers win probability | logit_full minus ablated model, test log loss +0.00009 [-0.00009, +0.00028]. |
| MLB-H04 | Rejected | Rest days matter | logit_full minus ablated model, test log loss -0.00006 [-0.00022, +0.00011]. |
| MLB-H05 | Rejected | Park factor improves home-win probability | logit_full minus ablated model, test log loss +0.00015 [+0.00002, +0.00028]. |
| MLB-H06 | Preliminary | Team runs are overdispersed relative to Poisson | CRPS -0.04734 [-0.05131, -0.04343]; over-8.5 log loss -0.00742 [-0.01036, -0.00458]. |
| MLB-H07 | Rejected | Base-out simulation gives a better run distribution than NegBin | Markov minus NegBin: CRPS -0.00055 [-0.00087, -0.00024]; over-8.5 log loss +0.00013 [-0.00032, +0.00059]. Practically identical. |
| MLB-H08 | Inconclusive | Regularised logistic beats log5 for plate-appearance K and BB | K -0.00096 [-0.00109, -0.00083] (min -0.001); BB -0.00059 [-0.00069, -0.00049] (min -0.0005). |
| MLB-H09 | Preliminary | Handedness splits add out-of-sample PA value | With minus without handedness: K -0.00038 [-0.00046, -0.00029]; BB -0.00046 [-0.00053, -0.00039]. |
| MLB-H10 | Rejected | Gradient boosting beats logistic regression on PA outcomes | gbm minus logit: K +0.00007 [-0.00000, +0.00014]; BB -0.00002 [-0.00007, +0.00003]. |
| MLB-H11 | Preliminary | Air density adds value beyond EV, LA, spray and fences | HR log loss -0.00074 [-0.00100, -0.00049]; distance CRPS -0.249 [-0.290, -0.209] ft; air+wind on top of park identity -0.00133 [-0.00165, -0.00102]. |
| MLB-H12 | Rejected | Wind relative to the batted ball adds value | HR log loss -0.00031 [-0.00046, -0.00017]; distance CRPS -0.026 [-0.037, -0.016] ft. Reliable but below the minimum effect. |
| MLB-H13 | Rejected | Full air density (pressure, humidity) beats temperature alone | HR log loss +0.00007 [-0.00008, +0.00023]; distance CRPS -0.054 [-0.068, -0.039] ft. |
| MLB-H14 | Preliminary | Temperature and wind improve game run forecasts | With minus without weather: team-runs CRPS -0.00380 [-0.00535, -0.00222]; over-8.5 log loss -0.00242 [-0.00376, -0.00108]. |

## What failed or added nothing

- Bullpen workload, bullpen quality, rest and park added no win-probability value beyond the other features.
- Boosting did not beat logistic regression for game winners or plate appearances in a meaningful way.
- The base-out simulation matched the NegBin almost exactly; extra structure bought nothing.
- Strikeout logistic model fell just short of the pre-registered 0.001 gain over log5.
- Fly-ball distance gain from air and wind was below the pre-registered 0.5 ft CRPS threshold.

## Limitations

- Temperature coefficient 0.00359 (se 0.00031) per deg F and wind-out coefficient 0.00302 (se 0.00058) per mph are Poisson GLM estimates on 50,316 team-games 2016-2026; observational, game-clustered errors, not causal.
- Weather improved test team-run CRPS only marginally (see hypothesis MLB-H14); treat as estimated, not validated.
- Rosters, injuries, lineups and off-season transactions after 2026 are not modelled.
- Run multipliers are regressions on team and starter rates; home/away scores are drawn independently.
- Not betting advice.
- Physics models are conditional on contact and are not pre-game forecasts.
- One chronological test period; no independent replication yet. Seven experiments and many secondary comparisons: intervals are not multiplicity-adjusted.
- No prospective forecasts were recorded (off-season).

## Next actions

1. Auditor replication (run order below).
2. Projected lineups and reliever-level availability.
3. Statcast whiff/zone/velocity priors for K and BB; umpire and catcher.
4. Per-season drag and humidor terms; hourly field wind.

Run order: `uv run python -m labs.baseball.<m>` for m in download, features, games, runs, pa, physics, report; then `uv run python -m apex.scoring`.
