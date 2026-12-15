# Intelligence Phase II preregistration (written 2026-12-14, before any Phase II test metric)

Status rule (all): Preliminary if the 95% date-clustered bootstrap CI of (primary - baseline) is below 0 and the
difference is at least the minimum effect; Rejected if the difference is >= 0; otherwise Inconclusive.
No feature uses closing-market data. Closing total (E05) is a labelled benchmark only.

| Exp | Target | Train | Validation | Test | Baseline | Primary | Metric | Min effect |
|---|---|---|---|---|---|---|---|---|
| INT-E05 | NFL total points, outdoor non-neutral games | 2009-21 | 2022-23 | 2024-26 (to date) | team scoring ratings | + 24h-ahead forecast weather | CRPS | -0.05 |
| INT-E06 | NBA home win | 2018-19..2021-22 | 2022-23, 2023-24 | 2024-25..2026-27 (to date) | Elo + report >= 6h before tip | + change to the report >= 30 min before tip | log loss | -0.002 |
| INT-E07 | NBA home margin | same | same | same | same | same | CRPS | -0.03 |
| INT-E08 | NFL home win | 2013-18 | 2019-21 | 2022-24 | Elo + QB value of previous game's starter | QB value of injury-report-informed expected starter | log loss | -0.002 |
| INT-E09 | NFL home margin | same | same | same | same | same | CRPS | -0.03 |

E05. Baseline: ridge on EW points for and against of both teams, EW league scoring level, week, playoff flag;
rating half-life and season carry chosen on validation. Refit per evaluation season on all earlier seasons.
Weather enters training and validation as ERA5 reanalysis (no day-ahead forecasts exist before 2024); the feature
set is chosen on validation among {wind}, {wind, wind above 12 mph}, {wind, precipitation, degrees below 40F}.
Test primary applies those coefficients to Open-Meteo previous_day1 values (issued about 24h+ before). Secondary,
not decisive: previous_day3 values; ERA5 observed (upper bound); closing total. Kickoff window = 4 hourly values.

E06/E07. Features from the lab's Phase I report code (status weights x recent minutes/points, recent-participation
weighted). "Change" = late minus early feature. Games need a submitted report from both teams at both cutoffs.
Secondary, not decisive: 24h early cutoff; the 2026-27 games alone (not previously used by this lab).

E08/E09. QB value = the football lab's shrunk dropback EPA (its validation-tuned qb_hl/qb_k/qb_prior), not a new
player model. Expected starter: the previous game's starter unless the injury report stamped before kickoff lists him
Out or Doubtful; then the team's other quarterback with the most recent dropbacks who is not so listed (none:
replacement prior). If the team's usual starter (most starts in its last 16 games) missed the previous game as
injury-listed Out/Doubtful and is this week on the report with another status or none, he is expected to start.
Secondary, not decisive: actual starter (hindsight upper bound); no QB information.

Test seasons 2024-25, 2025-26 (NBA) and 2022-24 (NFL) were seen in Phase I and are not fresh. NFL weather 2024-26
has not been scored by this lab but the football lab has used observed weather for those seasons.
