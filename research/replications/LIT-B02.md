# LIT-B02 Szczecinski (2022), G-Elo: margin of victory via adjacent categories — verdict: REPRODUCED (EPL)

(New id. It is the paper at the URL recorded for LIT-070, arXiv 2010.11187; it is not Kovalchik's margin paper.)
Source read: full arXiv v3. Only the Premier League half is replicated (NFL belongs to another agent's sport).

## Original finding and method
Goal difference is cut into ordered categories with a multinomial (adjacent-categories) model; coefficients are
closed-form from category frequencies over 2009/10-2013/14 (eq. 43-46); step K fitted on the same seasons; ratings
reset each season; second half of 2014/15-2018/19 scored. Three-outcome log score: Elo-Davidson .9740; G-Elo D=1
.9696, D=2 .9690, D=3 .9703, seven categories .9679. RPS .2006/.1993/.1990/.1995/.1987.

## Reproduction (football-data.co.uk; `labs/replication/b/gelo.py`)
Frequencies, alpha, delta, eta and K match Table 2. Log score .9740 / .9696 / .9691 / .9703 / .9679; RPS
.2006/.1993/.1991/.1995/.1987. Essentially exact.

## Out of period 2019/20-2025/26 (n=1330, same frozen coefficients)
Log score: Elo-Davidson .9945, D=1 .9919, D=2 .9906, D=3 .9897, seven categories .9902 (selected on training;
difference -0.0043 [-0.0085,-0.0001]), prior frequencies 1.0742. Meets the pre-registered 0.003.
REP-E25 stores only the home-win probability (the experiment contract is binary); there the gain is -0.0030
[-0.0067,+0.0006].

## Limitations
Optimisation-based coefficients, Bet365 comparison and accuracy figure not replicated (odds are not needed here).
Season-reset ratings make both models weak as practical forecasters; the gain under persistent, regressed ratings is
untested. Gains are about 0.4% of log score.

## Forecasting application
A clean way to add margin to any Elo (soccer-like discrete scores) without heuristic K multipliers. Contrast with
LIT-069: here both arms have their step size fitted, so the margin information itself carries the gain.
