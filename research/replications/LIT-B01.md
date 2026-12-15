# LIT-B01 Miller (2006), derivation of the Pythagorean won-loss formula — verdict: REPRODUCED (fit); forecasting use PARTIAL

(New id; not in papers.json.) Source read: arXiv math/0509698, sections 1-3 with the tables and test definitions.

## Original finding and method
If runs scored and allowed are independent Weibulls (shared shape gamma, shift -.5), win probability is
RS^g/(RS^g+RA^g). Per-team fits to the 14 AL teams of 2004 with bins .5 wide around integers (last: 9.5-11.5, 11.5+):
gamma mean 1.79 (sd .09) by least squares, 1.74 (sd .06) by maximum likelihood; mean absolute error of predicted
wins 4.19 (LS) and 5.77 (ML); chi-square tests mostly accept fit (20 df) and independence with structural zeros
(109 df). Observed best exponent quoted as 1.82.

## Reproduction (Retrosheet game logs; `labs/replication/b/pythag.py`)
LS gamma 1.788 (sd .076), ML 1.743 (sd .055); ML mean absolute win error 5.85 (LS 5.04). Team rows match, e.g.
Boston ML predicted wins 93.0 = 93.0, chi-square 15.63 / 83.19 identical; Toronto fit 41.18 identical. Some LS rows
and a few independence statistics differ slightly (e.g. CHA 154.2 vs 153.07).

## Out of period
Mean ML team gamma falls: 1.74 (2004), 1.68 (2005-19), 1.64 (2021-25). The exponent that best fits season win pct
is 1.80 (2005-19) and 1.72 (2021-25); RMSE at 1.82 is about 4.1 wins per 162. For 2004 alone the best direct-fit
exponent is 2.12.

## Forecast test (REP-E21): first half to second-half win pct, shrinkage tuned 2000-2004
| MSE | win pct | Pythagorean | shrunk win pct (k=44) | shrunk Pythagorean (k=22) |
|---|---|---|---|---|
| 2005-19 | .00681 | .00626 | .00584 | .00570 |
| 2021-25 | .00807 | .00833 | .00643 | .00708 |
Pooled 2005-25 Pythagorean minus win pct -0.00035 [-0.00080,+0.00008] (4.9% lower); shrunk vs shrunk +0.00006
[-0.00025,+0.00038]. The popular "Pythagorean predicts better" claim holds in 2005-19 against raw win pct, vanishes
against a properly shrunk win pct, and reverses in 2021-25. Verdict on forecasting: inconclusive.

## Limitations
The paper makes no forecasting claim; that part is our extension. 30 observations per season; no schedule or roster
adjustment; 2020 omitted.

## Forecasting application
Use Pythagorean strength as one input with shrinkage; do not treat run differential as automatically superior.
