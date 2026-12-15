# Tennis Phase II (2026-12-14)

Author statuses only (not audited). Non-commercial research data; no betting advice.
Pre-registration: `tennis_phase2_prereg.md`. Same TennisMyLife data as Phase I. Train 2005-2020, validation
2021-2023, test 2024 to 2026-11. **The test block was already seen, so none of this is a clean holdout.**

## Built (`labs/tennis/phase2/`)
- Strong Elo: games-margin-aware, overall + surface, idle regression, tuned on validation.
- State-space serve/return: Kalman-style means and variances per player (overall + surface), random-walk drift,
  tournament speed effect, match-day noise; the point-game-set-match chain is integrated over that uncertainty.
  Validation kept uncertainty in the serve **gap** and none in the common serve level.
- `ss_anchored`: the same distribution with the serve gap shifted to match the logistic win probability.

## Results (test; delta = primary minus baseline, negative is better; 95% date-clustered CI)
| ID | Question | n | Baseline | Primary | Delta | Status |
|---|---|--:|--:|--:|---|---|
| TEN-E11 | ATP winner: add state-space to strong logistic (log loss) | 8,786 | 0.6071 | 0.6061 | -0.0010 [-0.0019, -0.0001] | Rejected (< 0.002) |
| TEN-E12 | WTA winner, same | 7,814 | 0.6056 | 0.6049 | -0.0006 [-0.0011, -0.0002] | Rejected (< 0.002) |
| TEN-E13 | ATP total games vs Elo-conditional history (CRPS) | 8,472 | 3.6749 | 3.6127 | -0.0622 [-0.0784, -0.0468] | Preliminary |
| TEN-E14 | WTA total games | 7,580 | 3.2469 | 3.2148 | -0.0321 [-0.0419, -0.0218] | Preliminary |
| TEN-E15 | ATP deciding set (log loss) | 8,472 | 0.6277 | 0.6246 | -0.0032 [-0.0050, -0.0014] | Preliminary |
| TEN-E16 | WTA deciding set | 7,580 | 0.6419 | 0.6386 | -0.0033 [-0.0050, -0.0015] | Preliminary |

TEN-E14, E15 and E16 clear their minimum effects only narrowly; the intervals include smaller gains.

### Match-winner log loss (ATP / WTA)
| Model | ATP | WTA |
|---|--:|--:|
| Strong Elo | 0.6233 | 0.6161 |
| Strong Elo + rank, points, age | 0.6120 | 0.6085 |
| State-space point model, no uncertainty | 0.6358 | 0.6349 |
| State-space point model, with uncertainty | 0.6179 | 0.6105 |
| Phase I logistic | 0.6066 | 0.6060 |
| Logistic + margin Elo | 0.6071 | 0.6056 |
| Logistic + margin Elo + state-space | 0.6061 | 0.6049 |

- The point model with uncertainty beats the strong Elo (ATP -0.0054 [-0.0091, -0.0019]; WTA -0.0055
  [-0.0087, -0.0023]; secondary comparison) but stays well behind the logistic.
- Adding margin Elo to the logistic did nothing detectable.
- Markov-type totals had lost in Phase I. Integrating uncertainty is what changes this: CRPS against the same
  chain without it is -0.1386 (ATP) and -0.1170 (WTA). The no-uncertainty chain also loses to Elo-conditional
  history. This supports the MATH-E22/E23 lead; uncertainty and match-day noise are not separated here.

## Simulator export
**Not replaced.** On validation the state-space means improved games CRPS but worsened winner log loss against
the Phase I estimates (ATP 0.6237 vs 0.6173; WTA 0.6294 vs 0.6198), failing the pre-set rule. The export
(`artifacts/export/sports/tennis.json`) gains a Phase II results table and updated hypotheses only. The
simulator still ignores uncertainty because its contract has no field for it.

## Prospective (`labs/tennis/prospective.py`, tennis-v2.0)
Today it returns `[]`. ESPN's public scoreboard lists scheduled matches only for a WTA 125 event (Limoges),
which is outside the backtested main-tour population. A synthetic-schedule smoke test produced valid records
(nothing was written to the ledger).

**Needed for January 2027**
1. TennisMyLife `/data/2027.csv` and `2027_wta.csv` (fetched automatically once published; `/api/` is never used).
2. Check that ESPN event names or host cities resolve to history names; add new events to `SURFACE`. Unresolved
   events are skipped silently.
3. `apex/reconcile.py` needs a tennis branch: `apex.daily` requests plugin outcomes for player records only, so
   tennis game forecasts will not be scored otherwise. `outcomes()` in the plugin provides the parsing.
4. Totals use keys `total_games_mean/sd`, which the shared scorer does not score yet (only `p_home` would be).
5. Rank and points are those at the player's last recorded match.

## Limitations
No injuries or withdrawals, tournament-start dates only, no qualifying/Challenger/ITF history, diagonal filter
approximation, deciding-set rather than full set-count distribution for best-of-5, no multiplicity correction.
The Phase I `labs.tennis.export` overwrites the export and hypotheses; rerun the Phase II export after it.

## Reproduce
```
uv run python -m labs.tennis.pipeline
uv run python -m labs.tennis.phase2.experiments --stage val
uv run python -m labs.tennis.phase2.experiments --stage test
uv run python -m labs.tennis.phase2.export
uv run pytest labs/tennis -q
```
