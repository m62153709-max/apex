# LIT-A01: Leota et al. (2022), Eastward jet lag and NBA performance

Verdict: **partially reproduced** (direction yes, size and significance smaller in their period; no forecast value).
Full text read (CC BY): Frontiers in Physiology 13:892681, via Europe PMC PMC9245584. Not in papers.json.

## Original finding (quoted)
"Ten seasons comprising of 11,481 games" (2011/12-2020/21). Home teams with eastward jet lag: winning -6.03%
(p = 0.051), points differential -1.29 (p = 0.015); 2 h eastward -4.53. Raw margins: east +1.24, none +2.53, west
+2.91. No significant effects for away teams. Home counts none/west/east 10,411/619/451; away 9,583/928/970.

## Method
Mixed models with fixed jet-lag direction and random team, opponent and game-time factors, home and away analysed
separately; jet lag = time zones not yet re-synchronised (about 1 h per day); openers and bubble excluded.

## Reproduction (`sched.py`; effects in points from that team's view, SE in brackets)
The sample matches exactly (11,481 games). The paper does not fully specify the body-clock arithmetic; the primary
rule here (1 h per rest day, travel day excluded) gives counts home 10,316/627/538 and away 9,021/1,126/1,334, so
the classification is close but not identical. The alternative rule (travel day counts) gives only 51 home
eastward games and is clearly not theirs.

| sample | home east | home west | away east | away west |
|---|---|---|---|---|
| paper, raw difference vs none | -1.29 (p=.015) | +0.38 (ns) | ns | ns |
| 2012-2021, their random effects | -0.79 (0.59) | +0.46 (0.57) | -0.16 (0.42) | -1.33 (0.46) |
| 2012-2021, team-season fixed effects | -0.56 (0.56) | +0.50 (0.54) | -0.56 (0.40) | -1.36 (0.44) |
| 2022-2026, their random effects | -3.42 (0.94) | -1.38 (0.93) | +0.17 (0.70) | -1.19 (0.73) |
| 2022-2026, team-season FE | -3.63 (0.89) | -1.41 (0.88) | +0.22 (0.66) | -1.31 (0.69) |
| 2005-2011, team-season FE | -1.30 (0.58) | -0.48 (0.55) | -0.31 (0.42) | -1.51 (0.46) |

Home win-probability effect of eastward lag in their period: -1.1 pp (paper -6.03).

## Discrepancies
- Effect about 60% of theirs and not significant in their own window; team-season effects shrink it further.
- We find an away westward penalty (-1.3) that the paper does not report.
- The paper says no 3 h cases; we find 3 home and 7 away.
- Out of period the home eastward effect is larger (2022-2026) and also present in 2005-2011.

## Forecasting test (REP-E02, pre-registered)
Added to the rest model: test MSE -0.10 (95% CI -0.32 to +0.12), below the 0.3 minimum. Inconclusive.

## Limitations and application
Team location between games is assumed to be the last game city; no flight times; exposure is rare (about 5% of
home games), so even a real 1-3 point effect barely moves aggregate error. Not recommended as a model input;
worth logging prospectively.
