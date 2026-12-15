# Founder briefing, phase 1 (2026-12-13)

Built: shared scoring contract, five sport labs, literature review (75 entries), 96 hypotheses, independent audit,
forecast ledger (76 forecasts, none scored yet), local terminal.
Data: MLB 1.89M plate appearances and 1.26M batted balls; NBA 796k player box rows; NCAAM 96.5k rows;
NFL 991k plays; tennis 153k matches and 1.98M charted points.
Experiments: 62. Audited 38: 11 Validated, 13 Replicated, 5 Inconclusive, 9 Rejected. 24 maths studies unaudited.

| Sport | Test games | Winner picked correctly | Log-loss improvement over naive guess |
|---|--:|--:|--:|
| NCAA men | 24,535 | 72.3% | 18.8% |
| ATP | 8,786 | 66.5% | 12.5% |
| WTA | 7,814 | 66.5% | 12.6% |
| NBA | 5,651 | 66.2% | 10.8% |
| NFL | 1,341 | 65.6% | 10.0% |
| MLB | 7,280 | 56.0% | 1.8% |
Not strictly comparable: different naive baselines, test years and game filters.

Positive: official injury reports improve NBA forecasts (replicated; about half the lab's size under an
independent stronger-baseline check; archive is retrospective so not Validated).
Negative: the NFL closing market (log loss 0.6071) beat our best model (0.6194); several gains shrink against
stronger baselines; boosting, ensembling and recalibration mostly added nothing.
Full detail: `research/audits/AUDIT_REPORT.md`, `research/LEADERBOARD.md`, `LAB_STATE.md`, `NEXT_ACTIONS.md`.
