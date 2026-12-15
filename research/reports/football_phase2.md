# NFL Phase II report

Generated 2026-12-15 03:52 UTC by `labs/football/phase2/report.py` from saved experiments (`apex.scoring`). Pre-registration: `research/reports/football_phase2_prereg.md`. All unaudited.

## Data and splits
nflverse schedules, play-by-play, weekly player stats, snap counts (2012+), injury reports, players. Validation 2018-2021, test 2022-2026 (seen in Phase I, not fresh). Sample sizes are in the tables.

## Primary comparisons (test)
| experiment | title | metric | baseline | primary | model | delta | ci_lo | ci_hi | status |
|---|---|---|---|---|---|---|---|---|---|
| NFL-E10 | Tuned QB-aware Elo vs Phase I QB-Elo | log_loss | 0.6239 | 0.6264 | qbelo_tuned | 0.0026 | -0.0059 | 0.0115 | Rejected |
| NFL-E11 | Roster-aware features (injuries, snaps, offensive line) over tuned QB Elo | log_loss | 0.6264 | 0.6251 | roster_both | -0.0014 | -0.0047 | 0.002 | Inconclusive |
| NFL-E12 | QB passing yards: full distribution given playing | crps | 29.0664 | 28.3402 | blend | -0.7262 | -0.9701 | -0.4811 | Preliminary |
| NFL-E13 | Rushing yards: full distribution given playing | crps | 8.5478 | 8.472 | blend | -0.0759 | -0.1128 | -0.0361 | Inconclusive |
| NFL-E14 | Receiving yards: full distribution given playing | crps | 8.6814 | 8.5698 | mc | -0.1116 | -0.1374 | -0.0847 | Preliminary |
| NFL-E15 | Receptions: full distribution given playing | crps | 0.6584 | 0.6489 | mc | -0.0095 | -0.0119 | -0.0071 | Preliminary |
| NFL-E16 | Workload: targets: full distribution given playing | crps | 0.8626 | 0.847 | mc | -0.0156 | -0.0188 | -0.0123 | Preliminary |
| NFL-E17 | Workload: carries: full distribution given playing | crps | 1.4491 | 1.435 | blend | -0.0141 | -0.021 | -0.007 | Inconclusive |
| NFL-E18 | Workload: pass attempts: full distribution given playing | crps | 3.4003 | 3.3367 | blend | -0.0636 | -0.0835 | -0.0434 | Preliminary |
| NFL-E19 | Workload: offensive snaps: full distribution given playing | crps | 4.4614 | 4.3675 | qgb | -0.0939 | -0.1182 | -0.0695 | Preliminary |
| NFL-E20 | Participation probability p(play) | log_loss | 0.3393 | 0.2895 | xgb_full | -0.0498 | -0.0565 | -0.0421 | Preliminary |
| NFL-E21 | Correlated QB-receiver outcomes: joint exceedance | log_loss | 0.6703 | 0.6527 | copula | -0.0177 | -0.0237 | -0.0116 | Preliminary |

## Interpretation per experiment (copied from experiment records)
- **NFL-E10** (Rejected): Test log-loss difference qbelo_tuned minus elo_qb_v1: +0.0026 [-0.0059,+0.0115], n=1341; minimum effect -0.005. qbelo_tuned minus logit_full_v1 +0.0070 [+0.0003,+0.0140]; qbelo_tuned minus market +0.0194 [+0.0093,+0.0297]. 448 validation evaluations.
- **NFL-E11** (Inconclusive): Test log-loss difference roster_both minus qbelo_tuned: -0.0014 [-0.0047,+0.0020], n=1341; minimum effect -0.003. roster_both minus qbelo_recal -0.0017 [-0.0050,+0.0016]; roster_both minus roster_inj +0.0001 [-0.0016,+0.0019]; roster_both minus roster_ol -0.0008 [-0.0035,+0.0019]; roster_both minus logit_full_v1 +0.0057 [-0.0015,+0.0132]; roster_both minus market +0.0180 [+0.0079,+0.0282]. 
- **NFL-E12** (Preliminary): Test loss difference blend minus baseline: -0.7262 [-0.9701,-0.4811], n=2613; minimum effect -0.2907. Test CRPS baseline 29.066, blend 28.340. 50%/80% coverage baseline 0.501/0.801, blend 0.524/0.818.
- **NFL-E13** (Inconclusive): Test loss difference blend minus baseline: -0.0759 [-0.1128,-0.0361], n=9343; minimum effect -0.0855. Test CRPS baseline 8.548, blend 8.472. 50%/80% coverage baseline 0.544/0.828, blend 0.506/0.816. Unconditional (p_play mixture, n=13884): CRPS 6.396 -> 6.349, difference -0.0472 [-0.0713,-0.0213].
- **NFL-E14** (Preliminary): Test loss difference mc minus baseline: -0.1116 [-0.1374,-0.0847], n=19999; minimum effect -0.0868. Test CRPS baseline 8.681, mc 8.570. 50%/80% coverage baseline 0.602/0.864, mc 0.595/0.866. Unconditional (p_play mixture, n=25465): CRPS 7.285 -> 7.201, difference -0.0837 [-0.1033,-0.0631].
- **NFL-E15** (Preliminary): Test loss difference mc minus baseline: -0.0095 [-0.0119,-0.0071], n=19999; minimum effect -0.0066. Test CRPS baseline 0.658, mc 0.649. 50%/80% coverage baseline 0.690/0.902, mc 0.695/0.904. Unconditional (p_play mixture, n=25465): CRPS 0.566 -> 0.559, difference -0.0068 [-0.0088,-0.0047].
- **NFL-E16** (Preliminary): Test loss difference mc minus baseline: -0.0156 [-0.0188,-0.0123], n=19999; minimum effect -0.0086. Test CRPS baseline 0.863, mc 0.847. 50%/80% coverage baseline 0.635/0.887, mc 0.634/0.887. Unconditional (p_play mixture, n=25465): CRPS 0.755 -> 0.743, difference -0.0112 [-0.0138,-0.0083].
- **NFL-E17** (Inconclusive): Test loss difference blend minus baseline: -0.0141 [-0.0210,-0.0070], n=9343; minimum effect -0.0145. Test CRPS baseline 1.449, blend 1.435. 50%/80% coverage baseline 0.580/0.860, blend 0.501/0.815. Unconditional (p_play mixture, n=13884): CRPS 1.152 -> 1.140, difference -0.0120 [-0.0166,-0.0073].
- **NFL-E18** (Preliminary): Test loss difference blend minus baseline: -0.0636 [-0.0835,-0.0434], n=2613; minimum effect -0.0340. Test CRPS baseline 3.400, blend 3.337. 50%/80% coverage baseline 0.527/0.811, blend 0.500/0.803.
- **NFL-E19** (Preliminary): Test loss difference qgb minus baseline: -0.0939 [-0.1182,-0.0695], n=30045; minimum effect -0.0446. Test CRPS baseline 4.461, qgb 4.367. 50%/80% coverage baseline 0.527/0.831, qgb 0.548/0.847. Unconditional (p_play mixture, n=42286): CRPS 4.089 -> 4.044, difference -0.0444 [-0.0626,-0.0254].
- **NFL-E20** (Preliminary): Test loss difference xgb_full minus baseline: -0.0498 [-0.0565,-0.0421], n=42286; minimum effect -0.0050. Report features: xgb_full minus xgb_noreport -0.0751 [-0.0836,-0.0634].
- **NFL-E21** (Preliminary): Test loss difference copula minus independent: -0.0177 [-0.0237,-0.0116], n=2613; minimum effect -0.0030. Correlation of normal scores used for 2026: 0.411.

## All models
| experiment | split | model | n | loss | metric | coverage80 |
|---|---|---|---|---|---|---|
| NFL-E10 | val | elo_qb_v1 | 1083 | 0.6313 | log_loss |  |
| NFL-E10 | val | qbelo_tuned | 1083 | 0.6203 | log_loss |  |
| NFL-E10 | val | logit_full_v1 | 1083 | 0.6278 | log_loss |  |
| NFL-E10 | val | market | 1083 | 0.6109 | log_loss |  |
| NFL-E10 | test | elo_qb_v1 | 1341 | 0.6239 | log_loss |  |
| NFL-E10 | test | qbelo_tuned | 1341 | 0.6264 | log_loss |  |
| NFL-E10 | test | logit_full_v1 | 1341 | 0.6194 | log_loss |  |
| NFL-E10 | test | market | 1341 | 0.6071 | log_loss |  |
| NFL-E11 | val | qbelo_tuned | 1083 | 0.6203 | log_loss |  |
| NFL-E11 | val | qbelo_recal | 1083 | 0.6208 | log_loss |  |
| NFL-E11 | val | roster_inj | 1083 | 0.6208 | log_loss |  |
| NFL-E11 | val | roster_ol | 1083 | 0.6207 | log_loss |  |
| NFL-E11 | val | roster_both | 1083 | 0.6203 | log_loss |  |
| NFL-E11 | val | logit_full_v1 | 1083 | 0.6278 | log_loss |  |
| NFL-E11 | val | market | 1083 | 0.6109 | log_loss |  |
| NFL-E11 | test | qbelo_tuned | 1341 | 0.6264 | log_loss |  |
| NFL-E11 | test | qbelo_recal | 1341 | 0.6268 | log_loss |  |
| NFL-E11 | test | roster_inj | 1341 | 0.6249 | log_loss |  |
| NFL-E11 | test | roster_ol | 1341 | 0.6259 | log_loss |  |
| NFL-E11 | test | roster_both | 1341 | 0.6251 | log_loss |  |
| NFL-E11 | test | logit_full_v1 | 1341 | 0.6194 | log_loss |  |
| NFL-E11 | test | market | 1341 | 0.6071 | log_loss |  |
| NFL-E12 | val | baseline | 2176 | 30.1121 | crps | 0.777 |
| NFL-E12 | val | qgb | 2176 | 29.8871 | crps | 0.761 |
| NFL-E12 | val | mc | 2176 | 29.7748 | crps | 0.824 |
| NFL-E12 | val | blend | 2176 | 29.5771 | crps | 0.8 |
| NFL-E12 | test | baseline | 2613 | 29.0664 | crps | 0.801 |
| NFL-E12 | test | qgb | 2613 | 28.3773 | crps | 0.799 |
| NFL-E12 | test | mc | 2613 | 28.6012 | crps | 0.833 |
| NFL-E12 | test | blend | 2613 | 28.3402 | crps | 0.818 |
| NFL-E13 | val | baseline | 7604 | 8.836 | crps | 0.817 |
| NFL-E13 | val | qgb | 7604 | 8.8294 | crps | 0.811 |
| NFL-E13 | val | mc | 7604 | 8.7288 | crps | 0.816 |
| NFL-E13 | val | blend | 7604 | 8.7048 | crps | 0.806 |
| NFL-E13 | test | baseline | 9343 | 8.5478 | crps | 0.828 |
| NFL-E13 | test | qgb | 9343 | 8.5875 | crps | 0.828 |
| NFL-E13 | test | mc | 9343 | 8.4876 | crps | 0.82 |
| NFL-E13 | test | blend | 9343 | 8.472 | crps | 0.816 |
| NFL-E14 | val | baseline | 16703 | 9.119 | crps | 0.853 |
| NFL-E14 | val | qgb | 16703 | 9.1119 | crps | 0.84 |
| NFL-E14 | val | mc | 16703 | 8.9745 | crps | 0.862 |
| NFL-E14 | val | blend | 16703 | 8.9891 | crps | 0.844 |
| NFL-E14 | test | baseline | 19999 | 8.6814 | crps | 0.864 |
| NFL-E14 | test | qgb | 19999 | 8.707 | crps | 0.851 |
| NFL-E14 | test | mc | 19999 | 8.5698 | crps | 0.866 |
| NFL-E14 | test | blend | 19999 | 8.5914 | crps | 0.851 |
| NFL-E15 | val | baseline | 16703 | 0.6905 | crps | 0.883 |
| NFL-E15 | val | qgb | 16703 | 0.6913 | crps | 0.835 |
| NFL-E15 | val | mc | 16703 | 0.6788 | crps | 0.893 |
| NFL-E15 | val | blend | 16703 | 0.6825 | crps | 0.843 |
| NFL-E15 | test | baseline | 19999 | 0.6584 | crps | 0.902 |
| NFL-E15 | test | qgb | 19999 | 0.6619 | crps | 0.851 |
| NFL-E15 | test | mc | 19999 | 0.6489 | crps | 0.904 |
| NFL-E15 | test | blend | 19999 | 0.6533 | crps | 0.856 |
| NFL-E16 | val | baseline | 16703 | 0.9117 | crps | 0.865 |
| NFL-E16 | val | qgb | 16703 | 0.9058 | crps | 0.832 |
| NFL-E16 | val | mc | 16703 | 0.8961 | crps | 0.869 |
| NFL-E16 | val | blend | 16703 | 0.8967 | crps | 0.829 |
| NFL-E16 | test | baseline | 19999 | 0.8626 | crps | 0.887 |
| NFL-E16 | test | qgb | 19999 | 0.8597 | crps | 0.845 |
| NFL-E16 | test | mc | 19999 | 0.847 | crps | 0.887 |
| NFL-E16 | test | blend | 19999 | 0.8497 | crps | 0.846 |
| NFL-E17 | val | baseline | 7604 | 1.5201 | crps | 0.841 |
| NFL-E17 | val | qgb | 7604 | 1.5064 | crps | 0.81 |
| NFL-E17 | val | mc | 7604 | 1.5327 | crps | 0.814 |
| NFL-E17 | val | blend | 7604 | 1.4982 | crps | 0.79 |
| NFL-E17 | test | baseline | 9343 | 1.4491 | crps | 0.86 |
| NFL-E17 | test | qgb | 9343 | 1.4512 | crps | 0.836 |
| NFL-E17 | test | mc | 9343 | 1.4576 | crps | 0.835 |
| NFL-E17 | test | blend | 9343 | 1.435 | crps | 0.815 |
| NFL-E18 | val | baseline | 2176 | 3.4468 | crps | 0.801 |
| NFL-E18 | val | qgb | 2176 | 3.4046 | crps | 0.783 |
| NFL-E18 | val | mc | 2176 | 3.4101 | crps | 0.807 |
| NFL-E18 | val | blend | 2176 | 3.398 | crps | 0.786 |
| NFL-E18 | test | baseline | 2613 | 3.4003 | crps | 0.811 |
| NFL-E18 | test | qgb | 2613 | 3.3425 | crps | 0.803 |
| NFL-E18 | test | mc | 2613 | 3.3484 | crps | 0.825 |
| NFL-E18 | test | blend | 2613 | 3.3367 | crps | 0.803 |
| NFL-E19 | val | baseline | 24315 | 4.713 | crps | 0.806 |
| NFL-E19 | val | qgb | 24315 | 4.5895 | crps | 0.83 |
| NFL-E19 | val | mc | 24315 | 5.0617 | crps | 0.722 |
| NFL-E19 | val | blend | 24315 | 4.6734 | crps | 0.777 |
| NFL-E19 | test | baseline | 30045 | 4.4614 | crps | 0.831 |
| NFL-E19 | test | qgb | 30045 | 4.3675 | crps | 0.847 |
| NFL-E19 | test | mc | 30045 | 4.7422 | crps | 0.741 |
| NFL-E19 | test | blend | 30045 | 4.4178 | crps | 0.797 |
| NFL-E20 | val | baseline | 33923 | 0.3459 | log_loss |  |
| NFL-E20 | val | xgb_full | 33923 | 0.298 | log_loss |  |
| NFL-E20 | val | xgb_noreport | 33923 | 0.3683 | log_loss |  |
| NFL-E20 | test | baseline | 42286 | 0.3393 | log_loss |  |
| NFL-E20 | test | xgb_full | 42286 | 0.2895 | log_loss |  |
| NFL-E20 | test | xgb_noreport | 42286 | 0.3647 | log_loss |  |
| NFL-E21 | val | independent | 2176 | 0.6541 | log_loss |  |
| NFL-E21 | val | copula | 2176 | 0.6408 | log_loss |  |
| NFL-E21 | test | independent | 2613 | 0.6703 | log_loss |  |
| NFL-E21 | test | copula | 2613 | 0.6527 | log_loss |  |

## Frozen configurations (validation-selected)
```
{
 "games": {
  "elo": {
   "k": 10,
   "hfa": 35,
   "carry": 0.6,
   "c": 500,
   "clev": 550,
   "beta": 0.0,
   "qb_hl": 32,
   "qb_k": 250,
   "qb_prior": 0.0,
   "draft": 0.04,
   "rest": 3,
   "hfa_lr": 3.0,
   "playoff": 0.85,
   "mov": true
  },
  "val_log_loss_qbelo": 0.6203411272650774,
  "evaluations": 448,
  "roster_model": "roster_both",
  "C": 0.1,
  "roster_val": 0.620250787121205
 },
 "players": {
  "stats": {
   "pass_yds": {
    "baseline": {
     "hl": 8,
     "form": "share",
     "k": 20,
     "bypos": false,
     "val_crps": 30.112107595372382
    },
    "depth": 3,
    "val_crps": {
     "baseline": 30.112107595372382,
     "qgb": 29.887143662513477,
     "mc": 29.774752923304742,
     "blend": 29.57705077210673
    },
    "primary": "blend"
   },
   "rush_yds": {
    "baseline": {
     "hl": 2,
     "form": "share",
     "k": 20,
     "bypos": true,
     "val_crps": 8.836014517623692
    },
    "depth": 5,
    "val_crps": {
     "baseline": 8.836014517623692,
     "qgb": 8.829412863576053,
     "mc": 8.728813818750366,
     "blend": 8.704791155979182
    },
    "primary": "blend"
   },
   "rec_yds": {
    "baseline": {
     "hl": 2,
     "form": "share",
     "k": 60,
     "bypos": true,
     "val_crps": 9.119012620390999
    },
    "depth": 5,
    "val_crps": {
     "baseline": 9.119012620390999,
     "qgb": 9.11191427610135,
     "mc": 8.97450030599959,
     "blend": 8.98910671074413
    },
    "primary": "mc"
   },
   "rec": {
    "baseline": {
     "hl": 2,
     "form": "share",
     "k": 60,
     "bypos": false,
     "val_crps": 0.6905456623670064
    },
    "depth": 5,
    "val_crps": {
     "baseline": 0.6905456623670064,
     "qgb": 0.6913479001433852,
     "mc": 0.6787598036280909,
     "blend": 0.682500440751057
    },
    "primary": "mc"
   },
   "targets": {
    "baseline": {
     "hl": 2,
     "form": "share",
     "k": 0,
     "bypos": false,
     "val_crps": 0.9116596090560698
    },
    "depth": 5,
    "val_crps": {
     "baseline": 0.9116596090560698,
     "qgb": 0.9057972219112359,
     "mc": 0.8961128074131727,
     "blend": 0.8967443725387355
    },
    "primary": "mc"
   },
   "carries": {
    "baseline": {
     "hl": 2,
     "form": "share",
     "k": 0,
     "bypos": true,
     "val_crps": 1.5201422334428512
    },
    "depth": 5,
    "val_crps": {
     "baseline": 1.5201422334428512,
     "qgb": 1.5063748577254863,
     "mc": 1.5327196212519727,
     "blend": 1.4982061159398783
    },
    "primary": "blend"
   },
   "pass_att": {
    "baseline": {
     "hl": 8,
     "form": "raw",
     "k": 0,
     "bypos": false,
     "val_crps": 3.446780222060998
    },
    "depth": 3,
    "val_crps": {
     "baseline": 3.446780222060998,
     "qgb": 3.404654563533666,
     "mc": 3.410133272058824,
     "blend": 3.3980116152825457
    },
    "primary": "blend"
   },
   "snaps": {
    "baseline": {
     "hl": 2,
     "form": "share",
     "k": 0,
     "bypos": true,
     "val_crps": 4.713031199612359
    },
    "depth": 5,
    "val_crps": {
     "baseline": 4.713031199612359,
     "qgb": 4.589519688961703,
     "mc": 5.061717961020861,
     "blend": 4.673437039684351
    },
    "primary": "qgb"
   }
  },
  "rho": 0.41072799623488
 }
}
```

## What failed
- NFL-E10: Tuned QB-aware Elo vs Phase I QB-Elo (Rejected)
- NFL-E11: Roster-aware features (injuries, snaps, offensive line) over tuned QB Elo (Inconclusive)
- NFL-E13: Rushing yards: full distribution given playing (Inconclusive)
- NFL-E17: Workload: carries: full distribution given playing (Inconclusive)
- The tuned QB-Elo improved strongly on validation and did not carry over to test (NFL-E10): about 450 evaluations on four seasons overfit. The ledger keeps the audited logit_full.

## Prospective plugin
`labs/football/prospective.py` (nfl-v2.0): 16 game and 296 player records offered at generation time. Nothing was recorded to the ledger by this lab. Game p_home: logit_full (NFL-E02, Replicated); margin/total ridge (NFL-E05/E06, Validated). Old gbm and market-free alternatives are in factors.alternative_p_home.

## Limitations
- 2025-26 injury files have no timestamps; earlier stamps are last-modified times, not archives.
- Observed (not forecast) weather in history; neutral values prospectively.
- New signings and rookies without a snap are not forecast. Depth charts were not used.
- Workload for passing assumes the announced starter. CRPS uses nine quantiles.
- Many comparisons without multiplicity correction.

## Next actions
- Independent audit of NFL-E10..E21; score the ledger after games.
- Forecast weather, timestamped injury archive, joint team-level passing simulation.
