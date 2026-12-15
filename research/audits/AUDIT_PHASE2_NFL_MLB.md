# Independent audit, Phase II batch two: NFL-E10..E21 and MLB-E08..E19 (2026-12-15)

Scope: `research/reports/football_phase2.md`, `baseball_phase2.md`, their pre-registrations, `labs/football/phase2/`,
`labs/baseball/phase2/`, and the football prospective plugin. Basketball, tennis, intelligence and replications are
audited elsewhere. Per-experiment verdicts: `research/audits/<ID>.json`. Code: `labs/audit/phase2/{b2_rescore,
nfl_leak,nfl_strong_baseline,mlb_susp_compare,plugin_check,verdicts_b2}.py` with their `.json` outputs.
Nothing was written to `artifacts/ledger/`; `apex.daily` was not run (only `run_plugin` for forecasts and outcomes).

**Verdicts: 0 Validated, 12 Replicated, 11 Inconclusive, 1 Rejected.** Never Validated: every test season (NFL
2022-26, MLB 2024-26) was seen in Phase I, so only prospective results can be clean.

| ID | Author | Audit | Reason |
|---|---|---|---|
| NFL-E10 | Rejected | Rejected | Worse than Phase I QB-Elo; 450 validation evaluations |
| NFL-E11 | Inconclusive | Inconclusive | Below minimum; roster_ol/both not reproducible (hash-seed tie-break) |
| NFL-E12 | Preliminary | Replicated | -0.726; survives own-history challenger (-0.600) |
| NFL-E13 | Inconclusive | Inconclusive | Below 1% minimum |
| NFL-E14 | Preliminary | Replicated | -0.112; vs challenger -0.097 |
| NFL-E15 | Preliminary | Replicated | -0.0095 |
| NFL-E16 | Preliminary | Replicated | -0.0156 |
| NFL-E17 | Inconclusive | Inconclusive | Below minimum |
| NFL-E18 | Preliminary | Replicated | -0.064; vs challenger -0.044 |
| NFL-E19 | Preliminary | Replicated | -0.094; vs challenger -0.079 |
| NFL-E20 | Preliminary | Replicated | -0.0498 (-0.0521 after fixing wrong 2026 wk14 labels) |
| NFL-E21 | Preliminary | Replicated | Narrow: constant vs constant, confirms positive dependence |
| MLB-E08 | Preliminary | Replicated | -0.0246; mostly workload+lineup, PA model itself -0.0024 ns |
| MLB-E09,10,11,12,14 | Inconclusive | Inconclusive | Below pre-registered minima |
| MLB-E13 | Preliminary | Inconclusive | Clears minimum by 0.00009; 2026 below it; 0.24% of CRPS |
| MLB-E15 | Preliminary | Replicated | -0.00223 log score |
| MLB-E16 | Preliminary | Inconclusive | Not better than Phase I starter features; 2025 below minimum |
| MLB-E17 | Preliminary | Replicated | -0.0057 |
| MLB-E18 | Preliminary | Replicated | Retention 0.87 [0.62, 1.28] |
| MLB-E19 | Preliminary | Inconclusive | -0.0289 vs weak baseline; -0.0068 vs fair comparator (min -0.01) |

(NFL: 8 Replicated, 3 Inconclusive, 1 Rejected. MLB: 4 Replicated, 8 Inconclusive.)

## Metric recomputation
All 24 primary deltas reproduce from saved predictions with independent scoring code (own log loss, discrete CRPS,
pinball CRPS, cluster bootstrap): max difference below bootstrap noise. Intervals were recomputed with day, ISO-week,
game and (player experiments) player clusters; the widest is used. No primary changes sign or loses significance;
all clear Holm over 24 primaries (bootstrap p floor 1/2000). The only primaries not significant are NFL-E10 and E11.
Scratch-copy reruns reproduced NFL-E10, E12, E20 exactly and E11 only for non-OL models. NFL-E13..E19, E21 and all MLB
experiments were not rerun (shared machine load average reached 100); their saved predictions were rescored instead.

## Leakage
- **NFL player table**: all snap counts, stat lines and injury statuses after 2023-10-01 were permuted; no column of
  any earlier row changed (`nfl_leak.json`). Injury timestamps 2022-24 sit 24-77 h before kickoff (median 47 h): the
  Friday final report. 2025-26 have no stamp.
- **MLB suspended games (36 of 27,619; 8 in the test period)**: measured by excluding every test row of the two teams
  inside each suspension window (231 of 14,574 E08 rows, 3,324 of 213,173 E09-11 rows, 8,946 PA rows, etc.).
  Primary-minus-baseline barely moves: E08 -0.02456 -> -0.02376, E09 -0.00038 -> -0.00036, E11 -0.00065 -> -0.00060,
  E12 -0.00088 -> -0.00086, E14 -0.00137 -> -0.00129, E15 -0.00223 -> -0.00222, E16 -0.00212 -> -0.00201, E17 -0.00574
  -> -0.00564, E19 -0.02892 -> -0.02900, E10/E13 unchanged. **Results survive.** Caveat: this is a bound by exclusion,
  not a rerun with a corrected pipeline (the rerun was abandoned for load). E18 and the Phase I game features already
  exclude suspended games. The lab's own workload leakage check still fails until the code is fixed.
- Amendment order: the `players.py` team-in-merge fix (file time 22:43) precedes the first successful save of E08-E14/E19
  (the save asserts unique event ids, so earlier runs would have crashed); `players_info.json` 23:38. This is
  consistent with the amendment text but cannot be proved without version control. The pre-registration file itself was
  last edited at 00:18 (amendments appended) and its original text cannot be verified as pre-dating the E15 run (17:41).
  `report.py` re-saves every MLB experiment, so `saved_at` shows 00:20 for all and original save times are lost.
- Candidate rule excludes 1.7% of actual starters (returners, new arrivals) from the pre-lineup MLB scoring.

## Participation and conditioning
NFL E12-E19 are conditional on playing (and E12/E18 on the listed starting QB); unconditional mixtures reported only as
secondary, and they use E20's p(play). MLB E09-E11 are unconditional (p(start) from earlier games, 0 if absent); E08
conditional on starting; E12-E14 post-lineup, labelled. This is acceptable provided forecasts say which.

## Baseline strength
- NFL: lab baselines are tuned on 64 configurations; blending them with a player's own recent distribution (weights
  chosen on validation) barely helps (weights 0-0.1), and the lab primaries still beat that challenger by -0.600
  (E12), -0.064 (E13), -0.097 (E14), -0.0095, -0.0156, -0.0133, -0.044, -0.079. Baseline half-lives sit at the lowest grid
  edge for six of eight targets, so under-tuning is possible. E11's baseline is not the best available: roster_both is
  worse than Phase I logit_full_v1 (+0.0057). Elo parameters hit grid edges (k, clev, beta, qb_prior).
- MLB-E08: of the -0.0246, boosted workload accounts for -0.0139 and lineup for most of the rest; the multinomial PA
  model over tuned log5 with identical lineup and workload is -0.0024 [-0.0057,+0.0007].
- MLB-E19: see below.

## Multiple comparisons and effect sizes
Holm over the 24 primaries leaves 22 significant. The labels depend on pre-registered minima, several of which are tiny
for MLB (0.0005-0.001 CRPS, 0.1-0.3% of the loss); E13's Preliminary status rests on a 0.00009 margin. NFL players: eight
targets, each primary chosen among three models on validation; consistent with test, no sign of selection on test.

## Team-hits attribution (MLB-E19)
Not supported. Simulation minus independent: -0.0289. Independent with a shared effect minus independent: -0.0221
(76%). Simulation minus independent-with-effect: -0.0068 [-0.0097,-0.0041], below the -0.01 minimum (validation: -0.0006).
Simulation with no effect minus simulation: -0.0003 (identical). The baseline is under-dispersed (80% coverage 0.753) and the
independent-plus-effect model chose its sd 0.3 at the top edge of the grid. The gain is dependence/overdispersion
generally, not evidence for a particular shared-effect mechanism. Scratch grid extension to 0.8 was prepared but not run.

## NFL prospective plugin dry run (`run_plugin('football','forecasts')`, 312 records, 16 games, 296 players)
Passes: all contract keys present; kind/lab set; model_version nfl-v2.0 (no clash with the 17 Phase I NFL ledger keys);
312 unique keys; every event_start matches the refreshed schedule (0 mismatches), 68-164 h ahead, tz-aware;
information_cutoff before now; game ids are nflverse ids; player ids `<game>:p<gsis>`; p_home 0.155-0.870; quantiles
monotone; at most 200 players per ET day. `outcomes()` was run through `run_plugin` on real week-14 games: stat lines
match the nflverse files; unknown player returns played=False; a game without snaps (PIT@JAX) and a future game return nothing.

**Defects found:**
1. Player `limitations` text prints the authors' statuses ("unaudited (NFL-E12 Preliminary ...)") read from experiment
   metadata, not `research/audits/`. After this audit it will be wrong. It should read the audit record.
2. The schedule QB field is treated as announced. All 30 teams with a week-14 and week-15 listing have the same QB (historic
   change rate 11.3%; chance of zero changes about 3%). It looks carried forward; confirm before relying on "listed QB".
   Record the field with retrieval time.
3. Every player record (296) uses the no-report p(play) (no week-15 injury rows exist yet, status "not listed"). When partial
   mid-week reports appear the code switches to the full model, trained only on Friday final reports (train-serve mismatch).
4. 80 records have negative quantiles; for `carries` (a count) q05 is slightly negative (-0.06). Clip counts at 0.
5. `data_completeness` does not say that week-14 PIT@JAX has results but no snaps/stat lines (roles for PIT and JAX are stale)
   or that play-by-play for it is missing only appears in the free text.
6. DET@MIN p_home 0.4985 vs margin +0.4 (disclosed as possible). Two different models feed one record.
7. Backtest label defect: the frozen 2026 raw files lack week-14 snaps, so 402 NFL-E20 test rows are labelled did-not-play
   (see NFL-E20.json); do not retrain on those rows.
8. NFL-E11 is not reproducible run to run (`d_ol_ready` set-order tie-break); fix by sorting with a deterministic key.

## Other defects to fix (not changed)
- MLB `workload.py`, `participation.py`, team history key suspended games to the original date; defer updates to the
  resumption date or drop them (Phase I `features.py` drops them).
- `players_config.json`/`PL.CACHE` are loaded without version check; a model change would not alter `model_version`.
- `apex.scoring` central CRPS for MLB-E15 is over an arbitrary class order (known).

## Required before prospective NFL forecasts are written
Fix 1 (audit status text), 4 (clip counts), 5 (completeness text); decide on 2 and 3 (either archive the QB field and
use only announced starters, or label QB forecasts as carry-forward; either gate mid-week partial reports or train on
partial snapshots). Items 6-8 are not blockers.

## Reproduce
`uv run python -m labs.audit.phase2.{b2_rescore,nfl_leak,nfl_strong_baseline,mlb_susp_compare,verdicts_b2}`;
`uv run python -m labs.audit.phase2.plugin_check <plugin_out.json>`.
