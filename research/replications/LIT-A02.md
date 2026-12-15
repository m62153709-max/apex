# LIT-A02: Lopez & Bliss (2024), Bye-Bye, Bye Advantage (NFL rest differential)

Verdict: **reproduced**. Full text read: https://arxiv.org/pdf/2408.10867 (incl. Table 1 category map and Table 4
dropped games). Not in papers.json.

## Original finding (quoted)
2002-2023. Bye advantage on point differential +2.21 (95% CrI 0.61, 3.80) before the 2011 CBA and +0.31
(-1.01, 1.64) after; constant-effect +1.11 (0.07, 2.15). Point spread: +0.39 (0.00, 0.78) before, +0.97 (0.65, 1.28)
after. Mini-bye +0.48 (-0.65, 1.57); MNF +0.14 (-0.86, 1.18); MNF in spreads +0.37 (0.14, 0.61).
Pr(post < pre) = 0.966 on margins.

## Method
Gaussian state-space: season-level team strengths with AR(1) evolution, linear home-advantage trend, MNF, mini-bye
and bye indicators (+1 home, -1 away); weakly informative priors; Stan.

## Reproduction
nflverse games.csv. Because the model is linear-Gaussian, `nfl.py` computes the exact posterior (hyperparameters
integrated on a grid) instead of MCMC. Sample 5,628 games (paper: 5,679 less 52 dropped). Category counts match
for equivalent rest 3,927 (3,932), MNF 290/410 (290/410), mini 221/305 (223/303), bye 298/297 (297/296).

| parameter | paper | here |
|---|---|---|
| bye, constant (margin) | 1.11 (0.07, 2.15) | 1.13 (0.10, 2.18) |
| bye pre-2011 (margin) | 2.21 (0.61, 3.80) | 2.21 (0.63, 3.81) |
| bye post-2011 (margin) | 0.31 (-1.01, 1.64) | 0.33 (-1.02, 1.67) |
| Pr(post<pre) | 0.966 | 0.962 |
| MNF / mini (margin) | 0.14 / 0.48 | 0.16 / 0.34 |
| bye pre / post (spread) | 0.39 / 0.97 | 0.41 / 1.01 |
| MNF / mini (spread) | 0.37 / -0.06 | 0.34 / -0.07 |

## Out-of-period (adding 2024-2025)
2002-2025 margin: bye pre 2.21, post 0.49 (-0.76, 1.74). Spread: post 1.01 (0.70, 1.31). 2011-2025 only: bye 0.49
(-0.75, 1.76), MNF 0.44 (-0.71, 1.57). Conclusion holds: the market still adds about 1 point for a bye, and
outcomes do not clearly show it (the interval also includes 1).

## Forecasting test (REP-E04, pre-registered)
Rest categories added to a decay-ridge model, coefficients from prior seasons: test 2020-2025 MSE +0.06
(95% CI -0.49 to +0.58). Inconclusive; no gain. Caveat: pre-registered coefficients pool pre-2011 seasons.

## Limitations and application
Small cells for mini-bye; observational; no quarterback control in our baseline. Do not add NFL rest terms to
margin models; if anything, a bye term of at most 0.5 point.
