# Replication summary (as of 2026-12-15)

Fourteen studies with write-ups. "Read" is what each write-up records; for LIT-007 and LIT-019 the source was re-read
when the write-up was finished. The other twelve rest on the earlier agents' statements and saved results.

| ID | Study | Verdict | Out of period / forecast value | Record |
|---|---|---|---|---|
| LIT-007 | Wheatcroft 2019, RPS vs Brier vs log score | partially | same ordering 2019-26; match 1 not matched | none (simulation) |
| LIT-008 | Ranjan & Gneiting, beta-transformed pool | reproduced (simulation); sport partially | NBA gain -0.0010 log loss, inconclusive | REP-E07 |
| LIT-016 | Brown 2008, batting shrinkage | reproduced | holds 2015-2025; 29% lower MSE than naive | REP-E20 |
| LIT-019 | Brill et al., times through the order | partially | jump/slope split fragile; forecast gap negligible | REP-E22 |
| LIT-027 | Entine & Small, NBA rest | reproduced | back-to-back persists, road-trip effect does not; test MSE -1.54 | REP-E01 |
| LIT-033 | Miller & Sanjurjo, hot-hand bias | reproduced | free-throw effect real, too small to use | REP-E06 |
| LIT-052 | Lopez et al., NFL randomness (NFL only) | reproduced | market calibrated 2016-25 | REP-E05 |
| LIT-055 | Manner, NBA margin models | reproduced (model results); spreads not testable | extensions still matter little | REP-E03 |
| LIT-067 | Kovalchik 2016, tennis models | partially | Elo's edge over rank logistic disappears | REP-E23 |
| LIT-069 | Angelini et al., weighted Elo | partially | gain vanishes once Elo's K is tuned | REP-E24 |
| LIT-A01 | Leota et al., eastward jet lag | partially | no forecast gain | REP-E02 |
| LIT-A02 | Lopez & Bliss, NFL bye | reproduced | no forecast gain | REP-E04 |
| LIT-B01 | Miller 2006, Pythagorean formula | reproduced (fit); forecasting partial | loses to shrunk win pct in 2021-25 | REP-E21 |
| LIT-B02 | Szczecinski, G-Elo (EPL only) | reproduced | 3-outcome gain -0.0043 holds; binary record -0.0030, interval includes 0 | REP-E25 |

LIT-A01, A02, B01, B02 are not in `research/literature/papers.json`.

## What to carry into APEX models
- Use: NBA back-to-back indicator; shrunk batting rates; a tuned K in tennis Elo; margin via G-Elo in soccer;
  log loss as the primary metric.
- Do not add: hot-hand terms, NFL bye/rest terms, jet lag, team-specific NBA variances.

## Caveats
- Retrospective test seasons had mostly been seen by other APEX work; none is a clean holdout.
- The independent auditor (2026-12-15, research/audits/AUDIT_REPORT.md) re-read the sources and matched the headline
  original numbers for LIT-007, 008, 016, 019, 027, 033, 052, 055, 069, A01, A02, B01, B02; LIT-067's results table could not
  be decoded (font encoding). Audit verdicts: REP-E01, E05, E20 Replicated; REP-E22, E23, E24 Rejected (E24 downgraded from
  the author's Preliminary); the rest Inconclusive. Nothing is Validated. The earlier note that only LIT-007 and LIT-019 were
  re-read applies to the finisher, not the auditor.
- `research/hypotheses/replication_a.json` exists; there is no matching file for the tennis/baseball/rating records.
