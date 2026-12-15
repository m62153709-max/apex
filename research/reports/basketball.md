# Basketball research report (APEX), 2026-12-13

Status of all work: **Preliminary**, unaudited. Research only; no betting advice.

## Data
sportsdataverse-data releases (CC-BY-4.0, ESPN-derived): NBA 2004-2027 team box, player box, schedules; NCAAM 2011-2027 team box and schedules; official NBA injury reports 2019-2027; ESPN public scoreboard JSON for results through 2026-12-13 and start times. Provenance: data/manifests/{nba,ncaam}.jsonl.
- NBA games used: 30,017; player rows read: 796,555. Counts are before the 5 NBA and 36 NCAAM results added from the scoreboard.
- NCAAM games used: 96,484.

## Validation issues recorded (data/processed/basketball/validation.json)
- nba: box_rows_raw=60050; schedule_rows_raw=30982; schedule_non_franchise_or_preseason_excluded=31; box_points_from_shooting_ne_score=3; completed_games_missing_box=14; implausible_possessions_set_missing=15; completed_games_used=30017; scoreboard_games_cross_checked=9; results_added_from_scoreboard=5; player_rows_raw=796555; team_games_player_points_ne_team_score=78; team_games_minutes_outside_230_320=25; completed_games_without_player_box=32
- ncaam: box_rows_raw=192652; schedule_rows_raw=100456; box_points_from_shooting_ne_score=121; completed_games_missing_box=176; completed_tied_or_zero_score_dropped=17; implausible_possessions_set_missing=3; completed_games_used=96484; same_day_same_matchup_duplicates_dropped=3; scoreboard_games_cross_checked=119; results_added_from_scoreboard=36
- Completed games missing box rows keep the schedule score; their possessions are imputed by the rating model.
- NBA regular-season games per team match the expected schedule (including shortened 2012, 2020, 2021; 2013 has one cancelled game; 2024+ teams reaching the in-season cup final show 83).
- 2026-27 injury-report rows include some date-only timestamps; 15 of 10,151 matched games would use one (checked 2026-12-13).

## Design
See research/reports/basketball_prereg.md (written before test scoring). Test = 2023-2027.

## Results (test seasons, from apex.scoring)

### BB-E01 NBA win probability: ratings, context ablations
Baseline `elo_mov`, primary `logit_full`, status Preliminary.

| model | n | log loss | Brier | acc | ECE | delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| ORACLE_upper_bound_not_a_forecast | 5,651 | 0.6117 | 0.2120 | 0.6673 | 0.0233 | -0.0082 [-0.0126, -0.0035] |
| logit_full | 5,651 | 0.6151 | 0.2132 | 0.6618 | 0.0168 | -0.0048 [-0.0084, -0.0011] |
| logit_full_minus_travel | 5,651 | 0.6152 | 0.2133 | 0.6606 | 0.0181 | -0.0047 [-0.0082, -0.0010] |
| logit_full_minus_form | 5,651 | 0.6154 | 0.2133 | 0.6641 | 0.0167 | -0.0045 [-0.0081, -0.0008] |
| logit_full_minus_availability_lagged | 5,651 | 0.6168 | 0.2141 | 0.6588 | 0.0181 | -0.0031 [-0.0060, -0.0003] |
| gbm_full | 5,651 | 0.6173 | 0.2140 | 0.6624 | 0.0213 | -0.0026 [-0.0060, +0.0009] |
| logit_full_minus_rest | 5,651 | 0.6175 | 0.2142 | 0.6563 | 0.0232 | -0.0024 [-0.0059, +0.0011] |
| logit_ratings | 5,651 | 0.6199 | 0.2155 | 0.6579 | 0.0219 | -0.0000 [-0.0025, +0.0025] |
| elo_mov | 5,651 | 0.6199 | 0.2156 | 0.6555 | 0.0148 | baseline |
| eff_ratings | 5,651 | 0.6200 | 0.2156 | 0.6565 | 0.0226 | +0.0001 [-0.0028, +0.0030] |
| elo_wl | 5,651 | 0.6236 | 0.2173 | 0.6509 | 0.0130 | +0.0037 [+0.0019, +0.0053] |
| record | 5,651 | 0.6277 | 0.2191 | 0.6468 | 0.0330 | +0.0078 [+0.0041, +0.0116] |
| home_rate | 5,651 | 0.6893 | 0.2481 | 0.5541 | 0.0319 | +0.0694 [+0.0608, +0.0780] |

### BB-E02 NBA margin distribution (Gaussian)
Baseline `elo_linear`, primary `ridge_full`, status Preliminary.

| model | n | CRPS | MAE | bias | cov50 | cov80 | cov95 | delta CRPS vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| ORACLE_upper_bound_not_a_forecast | 5,651 | 7.7526 | 10.817 | +0.136 | 0.483 | 0.760 | 0.918 | -0.1513 [-0.1912, -0.1101] |
| ridge_full_minus_travel | 5,651 | 7.8107 | 10.891 | +0.095 | 0.482 | 0.760 | 0.917 | -0.0931 [-0.1267, -0.0601] |
| ridge_full | 5,651 | 7.8111 | 10.894 | +0.096 | 0.482 | 0.759 | 0.916 | -0.0927 [-0.1266, -0.0597] |
| ridge_full_minus_form | 5,651 | 7.8165 | 10.901 | +0.025 | 0.482 | 0.760 | 0.917 | -0.0874 [-0.1205, -0.0546] |
| gbm_full | 5,651 | 7.8302 | 10.909 | +0.270 | 0.478 | 0.755 | 0.914 | -0.0736 [-0.1041, -0.0437] |
| ridge_full_minus_availability_lagged | 5,651 | 7.8378 | 10.944 | +0.136 | 0.476 | 0.761 | 0.917 | -0.0660 [-0.0908, -0.0412] |
| ridge_full_minus_rest | 5,651 | 7.8440 | 10.941 | +0.276 | 0.480 | 0.760 | 0.918 | -0.0598 [-0.0894, -0.0314] |
| ridge_ratings | 5,651 | 7.8758 | 10.996 | +0.249 | 0.473 | 0.764 | 0.917 | -0.0280 [-0.0454, -0.0095] |
| eff_ratings | 5,651 | 7.8836 | 11.008 | +0.092 | 0.473 | 0.764 | 0.917 | -0.0203 [-0.0413, +0.0030] |
| elo_linear | 5,651 | 7.9038 | 11.047 | +0.708 | 0.475 | 0.764 | 0.919 | baseline |
| const_home | 5,651 | 8.7103 | 12.310 | +0.686 | 0.456 | 0.766 | 0.917 | +0.8065 [+0.7177, +0.8914] |

### BB-E03 NBA total points distribution (Gaussian)
Baseline `team_rolling10`, primary `ridge_full`, status Preliminary.

| model | n | CRPS | MAE | bias | cov50 | cov80 | cov95 | delta CRPS vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| ridge_full | 5,651 | 10.3995 | 14.648 | +0.568 | 0.499 | 0.789 | 0.947 | -0.2476 [-0.3088, -0.1824] |
| gbm_full | 5,651 | 10.4223 | 14.679 | -0.492 | 0.493 | 0.788 | 0.944 | -0.2247 [-0.2887, -0.1601] |
| eff_total | 5,651 | 10.4736 | 14.750 | -0.118 | 0.496 | 0.792 | 0.946 | -0.1734 [-0.2439, -0.0987] |
| team_rolling10 | 5,651 | 10.6470 | 15.031 | +0.409 | 0.497 | 0.792 | 0.949 | baseline |
| league_avg | 5,651 | 11.2269 | 15.874 | -0.257 | 0.498 | 0.806 | 0.952 | +0.5799 [+0.4793, +0.6742] |

### BB-E04 NBA player points distribution
Baseline `season_avg`, primary `gbm_full`, status Preliminary.

| model | n | CRPS | MAE | bias | cov50 | cov80 | cov95 | delta CRPS vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| gbm_plus_injury | 118,304 | 3.1714 | 4.495 | +0.121 | 0.485 | 0.818 | 0.953 | -0.1467 [-0.1593, -0.1351] |
| gbm_full | 118,304 | 3.2054 | 4.536 | +0.049 | 0.479 | 0.814 | 0.950 | -0.1127 [-0.1225, -0.1038] |
| ridge | 118,304 | 3.2276 | 4.569 | +0.075 | 0.482 | 0.815 | 0.951 | -0.0905 [-0.0984, -0.0828] |
| ewma | 118,304 | 3.2897 | 4.644 | +0.016 | 0.490 | 0.811 | 0.946 | -0.0284 [-0.0366, -0.0205] |
| season_avg | 118,304 | 3.3181 | 4.677 | -0.170 | 0.492 | 0.812 | 0.945 | baseline |
| roll10 | 118,304 | 3.3519 | 4.725 | +0.007 | 0.494 | 0.810 | 0.943 | +0.0338 [+0.0242, +0.0436] |

### BB-E05 NBA player minutes distribution
Baseline `roll10`, primary `gbm_full`, status Preliminary.

| model | n | CRPS | MAE | bias | cov50 | cov80 | cov95 | delta CRPS vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| gbm_plus_injury | 118,304 | 3.3284 | 4.634 | +0.209 | 0.551 | 0.834 | 0.954 | -0.4589 [-0.4846, -0.4354] |
| gbm_full | 118,304 | 3.4256 | 4.775 | +0.130 | 0.542 | 0.828 | 0.950 | -0.3616 [-0.3827, -0.3422] |
| ridge | 118,304 | 3.5346 | 4.920 | +0.038 | 0.541 | 0.827 | 0.949 | -0.2527 [-0.2680, -0.2380] |
| ewma | 118,304 | 3.6932 | 5.137 | +0.027 | 0.541 | 0.823 | 0.947 | -0.0941 [-0.0998, -0.0884] |
| roll10 | 118,304 | 3.7873 | 5.250 | +0.007 | 0.544 | 0.821 | 0.945 | baseline |
| season_avg | 118,304 | 3.8748 | 5.401 | -0.323 | 0.540 | 0.823 | 0.950 | +0.0876 [+0.0640, +0.1115] |

### BB-E06 NCAAM win probability
Baseline `elo_mov`, primary `logit_full`, status Preliminary.

| model | n | log loss | Brier | acc | ECE | delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| logit_full | 24,535 | 0.5292 | 0.1792 | 0.7233 | 0.0131 | -0.0072 [-0.0087, -0.0056] |
| gbm_full | 24,535 | 0.5295 | 0.1793 | 0.7225 | 0.0098 | -0.0069 [-0.0084, -0.0053] |
| logit_ratings | 24,535 | 0.5297 | 0.1794 | 0.7228 | 0.0136 | -0.0066 [-0.0082, -0.0051] |
| eff_ratings | 24,535 | 0.5314 | 0.1800 | 0.7219 | 0.0113 | -0.0049 [-0.0072, -0.0026] |
| elo_mov | 24,535 | 0.5363 | 0.1819 | 0.7178 | 0.0119 | baseline |
| elo_wl | 24,535 | 0.5455 | 0.1855 | 0.7105 | 0.0150 | +0.0092 [+0.0078, +0.0105] |
| record | 24,535 | 0.5684 | 0.1937 | 0.7015 | 0.0075 | +0.0321 [+0.0285, +0.0357] |
| home_rate | 24,535 | 0.6516 | 0.2295 | 0.6334 | 0.0157 | +0.1152 [+0.1096, +0.1209] |

### BB-E07 NCAAM margin distribution (Gaussian)
Baseline `elo_linear`, primary `ridge_full`, status Preliminary.

| model | n | CRPS | MAE | bias | cov50 | cov80 | cov95 | delta CRPS vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| ridge_full | 24,535 | 6.4758 | 9.109 | -0.066 | 0.498 | 0.794 | 0.941 | -0.1116 [-0.1287, -0.0949] |
| gbm_full | 24,535 | 6.4848 | 9.122 | -0.081 | 0.497 | 0.792 | 0.939 | -0.1027 [-0.1202, -0.0860] |
| ridge_ratings | 24,535 | 6.4934 | 9.134 | -0.134 | 0.499 | 0.793 | 0.940 | -0.0940 [-0.1105, -0.0780] |
| eff_ratings | 24,535 | 6.5180 | 9.164 | -0.195 | 0.500 | 0.793 | 0.939 | -0.0694 [-0.0928, -0.0465] |
| elo_linear | 24,535 | 6.5875 | 9.262 | -0.021 | 0.499 | 0.795 | 0.941 | baseline |
| const_home | 24,535 | 8.2171 | 11.459 | -0.481 | 0.503 | 0.798 | 0.934 | +1.6296 [+1.5353, +1.7285] |

### BB-E08 NBA win probability with injury reports
Baseline `logit_full`, primary `logit_full_plus_injury`, status Preliminary.

| model | n | log loss | Brier | acc | ECE | delta vs baseline [95% CI] |
|---|--:|--:|--:|--:|--:|---|
| logit_full_plus_injury | 5,651 | 0.6112 | 0.2119 | 0.6647 | 0.0125 | -0.0035 [-0.0058, -0.0011] |
| ORACLE_upper_bound_not_a_forecast | 5,651 | 0.6115 | 0.2120 | 0.6604 | 0.0202 | -0.0032 [-0.0058, -0.0007] |
| logit_full | 5,651 | 0.6147 | 0.2132 | 0.6615 | 0.0096 | baseline |
| elo_mov | 5,651 | 0.6199 | 0.2156 | 0.6555 | 0.0148 | +0.0052 [+0.0026, +0.0079] |
| elo_wl | 5,651 | 0.6236 | 0.2173 | 0.6509 | 0.0130 | +0.0088 [+0.0056, +0.0121] |
| home_rate | 5,651 | 0.6893 | 0.2481 | 0.5541 | 0.0319 | +0.0746 [+0.0651, +0.0841] |

## Hypotheses (research/hypotheses/basketball.json)
| id | hypothesis | status | finding |
|---|---|---|---|
| BB-H01 | Margin-of-victory Elo forecasts better than win/loss Elo | Preliminary | Discovery/validation: +0.0038 log-loss gain [95% CI +0.0019, +0.0056], n=4949. Test 2023-2027: +0.0037 log-loss gain [95% CI +0.0019, +0.0053], n=5651 NCAAM test: +0.0092 log-loss gain [95% CI +0.0078, +0.0105], n=24535. |
| BB-H02 | Opponent-adjusted efficiency/pace ratings improve on MOV-Elo | Inconclusive | Discovery/validation: -0.0017 log-loss gain (NBA) [95% CI -0.0050, +0.0015], n=4949. Test 2023-2027: -0.0001 log-loss gain (NBA) [95% CI -0.0030, +0.0028], n=5651 NCAAM test: +0.0049 log-loss gain [95% CI +0.0026, +0.0072], n=24535. |
| BB-H03 | Back-to-back games cost points | Preliminary | Discovery/validation: +1.8470 points [95% CI +1.5235, +2.1705], n=21786. Test 2023-2027: +2.5944 points [95% CI +1.8400, +3.3489], n=5651 |
| BB-H04 | Longer travel hurts beyond rest | Inconclusive | Discovery/validation: +0.0446 points per 1000 miles [95% CI -0.1944, +0.2835], n=21786. Test 2023-2027: +0.4276 points per 1000 miles [95% CI -0.1074, +0.9627], n=5651 |
| BB-H05 | Eastward time-zone shift hurts the visitor | Inconclusive | Discovery/validation: -0.0175 points per hour (visitor, eastward) [95% CI -0.1986, +0.1635], n=21786. Test 2023-2027: +0.2697 points per hour (visitor, eastward) [95% CI -0.1301, +0.6696], n=5651 |
| BB-H06 | NBA home advantage has declined | Preliminary | Test 2023-2027: +1.2120 points of decline [95% CI +0.7360, +1.6879], n=17291 Season slope (decline per season, 2004-2026): +0.0810 points/season [95% CI +0.0552, +0.1068], n=23. |
| BB-H07 | Altitude venues (Denver, Utah) give extra home advantage | Inconclusive | Discovery/validation: +1.3032 points [95% CI +0.6323, +1.9742], n=21786. Test 2023-2027: +0.5260 points [95% CI -0.9928, +2.0447], n=5651 |
| BB-H08 | Early-season point differential regresses toward the mean | Preliminary | Discovery/validation: +0.3623 shrinkage (1-slope) [95% CI +0.3193, +0.4052], n=569. Test 2023-2027: +0.2818 shrinkage (1-slope) [95% CI +0.1932, +0.3704], n=120 |
| BB-H09 | Last-10 form adds information beyond ratings | Preliminary | Discovery/validation: +0.0274 points per point of last-10 margin [95% CI -0.0162, +0.0710], n=21786. Test 2023-2027: +0.1449 points per point of last-10 margin [95% CI +0.0606, +0.2292], n=5651 CAVEAT: not significant in discovery and the BB-E01/E02 form ablations show no forecasting gain. |
| BB-H10 | Lagged availability proxy predicts margin beyond ratings | Preliminary | Discovery/validation: +0.1816 points per availability unit [95% CI +0.1485, +0.2148], n=21786. Test 2023-2027: +0.1407 points per availability unit [95% CI +0.0941, +0.1872], n=5651 |
| BB-H11 | Knowing who plays is worth at least 0.01 log loss (upper bound) | Rejected | Discovery/validation: +0.0039 log-loss gain [95% CI +0.0015, +0.0064], n=4949. Test 2023-2027: +0.0034 log-loss gain [95% CI +0.0007, +0.0060], n=5651 CAVEAT: the played/not-played value sum is a coarse oracle, not a strict upper bound. |
| BB-H12 | Recent hot 3-point shooting regresses (beyond ratings) | Preliminary | Discovery/validation: +0.0485 points per percentage point [95% CI -0.0061, +0.1031], n=21786. Test 2023-2027: +0.1538 points per percentage point [95% CI +0.0209, +0.2867], n=5651 CAVEAT: not significant in discovery; needs replication. |
| BB-H13 | A multivariate player model beats the season-average points forecast | Preliminary | Discovery/validation: +0.0979 CRPS points [95% CI +0.0904, +0.1057], n=102404. Test 2023-2027: +0.1127 CRPS points [95% CI +0.1038, +0.1225], n=118304 vs last-10 average: +0.1465 CRPS points [95% CI +0.1384, +0.1553], n=118304. |
| BB-H14 | NCAAM home advantage exceeds NBA home advantage | Inconclusive | Test 2023-2027: +0.9758 points (NCAAM minus NBA) [95% CI +0.5019, +1.4497], n=18614 NCAAM conference home margin decline per season (excl. 2021, 2027): +0.0489 points/season [95% CI +0.0145, +0.0834], n=14. |
| BB-H15 | Playoff home advantage differs from regular season | Preliminary | Discovery/validation: +1.6054 points [95% CI +0.8752, +2.3355], n=21786. Test 2023-2027: +1.8656 points [95% CI +0.2794, +3.4517], n=5651 |
| BB-H16 | Official pre-game injury report improves win forecasts | Preliminary | Discovery/validation: +0.0060 log-loss gain [95% CI +0.0023, +0.0099], n=1323. Test 2023-2027: +0.0035 log-loss gain [95% CI +0.0011, +0.0058], n=5651 |

## What failed or did not help
- Gradient boosting did not beat the regularised linear/logistic model on any team-level task.
- Travel and season-to-date form groups added essentially nothing in the ablations (compare *_minus_travel, *_minus_form with the full model).
- Re-fitting a logistic map on NBA Elo was worse on validation than Elo's native formula.
- The ORACLE column is not a strict upper bound: it is a coarse played/not-played value sum, and in E08 the injury report matched it.

## Prospective forecasts
Ledger: 13 NBA and 46 NCAAM games (2026-12-14 and 15 US slates), model basketball-<sport>-logit+ridge-v1 (BB-E01/E06 win, matching margin ridge, total ridge). Injuries are NOT modelled; NBA player box data run through 2026-12-12; one NBA game was still in progress at cutoff.

## Exports
artifacts/export/sports/nba.json and ncaam.json (margin simulator). The simulator is an additive linear approximation and was not itself scored. NBA player margin_impact = box-score value proxy x injury-report regression coefficient (evidence: estimated, not causal).

## Limitations
- No lineup/on-off (RAPM) or tracking data; no NCAAM rosters or transfers.
- Gaussian margin/total/player distributions; player results are conditional on the player appearing.
- Arena coordinates are hand-entered approximations; neutral-site venues outside the listed cities fall back to the home arena.
- Player margin impacts assume additivity and may double-count long absences.
- Operational note: during the first download a `rm -r data/raw/nba` removed a few files another lab had just fetched there (data/raw/nba/intelligence and 11 manifest lines). All 40 intelligence files are present again after its subsequent fetch; the 11 earlier provenance lines were not restored.

## Next actions
1. Independent audit (rerun: acquire, refresh, build, nba_features, tune, exp_*, hypotheses, export).
2. Feed the latest injury report into pre-game forecasts (E08 model) on a daily schedule.
3. Lineup-level player ratings; unconditional player minutes model; NCAAM preseason priors.
4. Score ledger forecasts with record_outcome once games finish.

## Reproduce
`uv run python -m labs.basketball.{acquire,refresh,build,nba_features,tune,exp_nba,exp_injury,exp_ncaam,exp_player,hypotheses,forecast,export,report}` (one module at a time, in that order).
