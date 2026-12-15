# MLB lab pre-registration (written 2026-12-13, before any test metric was computed)

Regular-season games only. Sources: Retrosheet season CSVs (games, pitching lines, plate appearances, temp/wind),
sportsdataverse-data Statcast (batted balls), MLB Stats API (schedule, venues), Open-Meteo archive (pressure,
humidity). All tuning uses the validation block; test is run once.

| Exp | Task | Train | Val | Test | Baseline | Primary | Metric | Min. meaningful effect |
|---|---|---|---|---|---|---|---|---|
| MLB-E01 | home win | 2016-2021 | 2022-2023 | 2024-2026 | elo | logit_full | log loss | -0.002 |
| MLB-E02 | team runs distribution | 2016-2021 | 2022-2023 | 2024-2026 | poisson | negbin | CRPS | -0.02 runs |
| MLB-E03 | game total > 8.5 | 2016-2021 | 2022-2023 | 2024-2026 | poisson | negbin | log loss | -0.002 |
| MLB-E04 | PA strikeout | 2016-2021 | 2022-2023 | 2024-2026 | log5 | logit | log loss | -0.001 |
| MLB-E05 | PA unintentional walk | 2016-2021 | 2022-2023 | 2024-2026 | log5 | logit | log loss | -0.0005 |
| MLB-E06 | HR on batted ball | 2016-2022 | 2023 | 2024-2026 | geom (EV, LA, spray, fences) | geom_air_wind | log loss | -0.0005 |
| MLB-E07 | fly-ball distance | 2016-2022 | 2023 | 2024-2026 | geom | geom_air_wind | CRPS (Gaussian) | -0.5 ft |

2015 is used only to initialise rolling statistics and Elo.

Decisions fixed in advance:
- Home team is the positive class (fixed orientation). Starting pitcher features assume the actual starter was
  announced before the game (probable-pitcher assumption); openers and late scratches are not modelled.
- Retrosheet temperature and wind are the values recorded at game time, not forecasts. Weather results are
  therefore an upper bound on what a pre-game forecast would give.
- PA features use only earlier dates plus the pre-PA context (handedness, times through the order, park).
- Spray angle in E06/E07 is measured after contact: these are physics models conditional on batted-ball launch,
  not pre-game forecasts.
- Suspended and tied games are excluded.
- Secondary comparisons (other models, ablations) are reported but are not promoted to primary after test.

## Amendments (all made before any test metric was viewed)
- E01: Elo tuning grid widened on validation because the first optimum sat on the grid edge.
- E04/E05: shrinkage-prior grid extended downward (validation only; chosen values did not change).

## After test
- No model, feature or split was changed. The Coors subgroup split and the distance-residual effect sizes are
  post-hoc descriptive analyses.
