# bb_lineup Phase III pre-registration (written 2026-12-15 before any game-level test metric was computed)

Data: ESPN-derived play by play (sportsdataverse espn_nba_pbp, CC-BY-4.0, already cached in data/raw; the 2027 file fetched once with apex.data.fetch).
Stints reconstructed from box-score starters plus substitution events; games kept if reconstructed minutes are within 3 min of the box score
for every player and all lineups have 5 players (2018-2020 about 70-75% of games, 2021-2027 about 98-99%; 2016-2017 unusable, substitution log incomplete).

Splits (same as BB-E17/E18): rolling origin by season, training = all earlier seasons from 2019; validation 2022-2024; test 2025-2027 (all previously examined).
RAPM/dynamic hyper-parameters are selected ONLY on a stint-level rolling-origin holdout over months 2021-10..2024-07 (each month predicted from earlier months).
Game-level feature specifications are chosen on validation (2022-2024) log loss / CRPS; test is evaluated once for the frozen primary.

Comparators (same injury information, same 1h cutoff, same minutes model p_play x mhat from Phase II):
 (a) BB-E17/E18 primary `full_plus_roster_wowy_injury` (Phase II, untuned);
 (b) `wowy_tuned`: the same WOWY ridge with (lam, half-life, prior scale) selected on the validation block from 8 variants (baseline tuned as hard as the challenger);
 (c) `full_plus_injury` (simple injury adjustment); (d) `full` (no roster information).
Primary challengers (one per task, chosen on validation among RAPM variants): win (BB-E40) log loss; margin (BB-E41) Gaussian CRPS; total (BB-E42) Gaussian CRPS.
Primary contrast = challenger minus the better of (a),(b) on validation (named before test); also report vs (c),(d).
Metric: apex.metrics log_loss / crps_gaussian_each, date-clustered paired bootstrap 95% CI. Minimum meaningful effect: win 0.003 log loss, margin 0.03 CRPS, total 0.03 CRPS.
Holm correction over the three primaries. A gain below the minimum is Inconclusive however significant.
Secondary: subsets (games where a top-8 rotation player is out; new-team players) (BB-E45); interaction test at stint level (BB-E46):
low-rank synergy (rank 1,2,4; ridge mu grid) fitted on seasons <=2023, rank/mu chosen on 2024, evaluated on stints of 2025-2027; support = held-out weighted MSE gain with date-clustered CI excluding 0.
Oracle-minutes diagnostic (BB-E39): actual minutes instead of expected minutes, isolates rating quality from minutes uncertainty.
Failure/negative outcomes will be recorded as Inconclusive or Rejected. n_variants_tried is recorded in each experiment.
