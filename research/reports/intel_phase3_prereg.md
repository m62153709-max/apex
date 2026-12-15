# Intelligence Phase III preregistration (2026-12-15; written before any test metric exists)

Only counts were computed so far (`labs/intelligence/phase3/archive_inventory.py` -> `data/processed/intelligence_p3/archive_inventory.json`).
No forecast, outcome or loss metric has been computed on any archive row. `n_variants_tried` = 0.

## Sample available (inventory, 7 snapshots, 2026-12-14 22:25Z to 2026-12-15 06:39Z)
13 NBA events, 129 player-events with official status, 20 ever Questionable/Doubtful, 2 with a status change between
snapshots; NBA lineup rows are all "Expected" (0 Confirmed); NFL: 1 event (110 official rows). Cutoffs covered 1.0-26.6 h
before tip. Far below the 700-1,900 Q/D player-games needed (see `monid_reporter_proposal.md` section 5). **No
experiment can be run on this archive.** No INT-E10 result record is created; INT-E10 is reserved for the planned test.

## Pre-registered analysis plan (to run when the archive reaches the thresholds below)
| ID | Question | Data | Baseline | Challenger | Metric | Min effect |
|---|---|---|---|---|---|--:|
| INT-E10 | Does Expected-to-Confirmed starting-lineup change (and late official downgrades after T-3h) predict non-participation beyond the T-3h official status? | NBA archive, rows with retrieved_at in [T-6h, T-30min] | logistic on latest official status at T-3h + BB-E09 features | + indicators: lineup change flag, downgrade flag (K=2, fixed) | participation log loss, Q/D player-games | -0.01 |
| INT-E11 | Same for reporter/official posts (needs approval; see proposal) | Bluesky/official archive | as E10 | + K<=5 frozen claim indicators | as above | -0.01 |
Gate: run E10 only when the archive holds >= 1,000 Q/D NBA player-games with true retrieved_at at two cutoffs and
>= 100 Confirmed-lineup team-games (expected about mid-March 2027 if the collector runs daily). Primary: one fit on the first
60% of dates (chronological), evaluate once on the final 40%; date-clustered bootstrap, 1,000 reps. Status rule as in
`intelligence_phase2_prereg.md`: Preliminary if CI < 0 and effect >= minimum, Rejected if point estimate >= 0, else Inconclusive.
Multiplicity: Holm over E10 and E11 primaries; secondaries (T-90min, T-30min, minutes CRPS) listed, not decisive.
Placebo: shift challenger information 24h earlier. Leakage: rows usable only from retrieved_at; first snapshot has a
parser defect (many NBA rows lacking event id): excluded unless re-parsed from raw files, decision made before scoring.
Conditioning: participation is unconditional; minutes metrics conditional on playing, reported separately.
Mathematics: Bernoulli likelihood, logit link, offset = baseline logit, ridge prior N(0, 1) on K coefficients (shrinks to
the baseline), MAP by Newton; failure mode: collinearity of lineup-change with the official downgrade; identifiability
checked by reporting both marginal effects.
Selection data: none yet. Seen seasons: none involved (all rows prospective).
