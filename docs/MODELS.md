# Models

This document describes the models that exist in the code, with their likelihoods, priors, estimation methods and the
experiment IDs that test them. It covers only what was implemented. Where something was proposed but not run, or is an
approximation, it says so.

**Reading the results.** Every comparison is a pre-registered challenger against a baseline, scored on previously examined
test seasons. Audit statuses are the independent auditor's (see [AUDITING.md](AUDITING.md)); none of these models is
prospectively validated. Numbers here are copied from audit reports and experiment records; for the current table run
`python ops/release/stats.py`. Negative numbers mean the challenger was better (lower loss).

**What is not in the code.** There is no MCMC or Hamiltonian Monte Carlo, no Stan or PyMC model, no neural network, and no
reinforcement or deep learning. "Bayesian" here means conjugate or Gaussian updating (Kalman and assumed-density filters),
empirical-Bayes shrinkage, penalised likelihood as MAP estimation, type-II maximum likelihood for hyperparameters, and Laplace
approximations. Dependencies are NumPy, SciPy, statsmodels, scikit-learn and XGBoost.

## 0. Notation

Teams or players are indexed $i, j$; game $g$ has home side $h$ and away side $a$; $y_g$ is a binary outcome
$\mathbb{1}\{\text{home wins}\}$ or a margin; $\sigma(x) = 1/(1+e^{-x})$; $\Phi,\varphi$ are the standard normal cdf and pdf.
All features and ratings used to forecast game $g$ are computed from events strictly before it. All games on one calendar
date are predicted before any of that date's results update state.

## 1. Rating systems

### 1.1 Margin-of-victory Elo (basketball; `labs/basketball/ratings.py`, BB-E01, BB-E06, BB-E49)

Ratings $r_i$ start at 1500. With home advantage $\text{hca}$ (zero at neutral sites) the pre-game difference and win
probability are

$$ d_g = r_h - r_a + \text{hca}, \qquad p_g = \frac{1}{1 + 10^{-d_g/400}} . $$

After the game, with $y_g = \mathbb{1}\{\text{margin} > 0\}$ and winner's rating edge $w_g = d_g$ if home won, else $-d_g$:

$$ m_g = \frac{(|\text{margin}_g| + 3)^{0.8}}{\max(7.5 + 0.006\, w_g,\; 1)}, \qquad
r_h \mathrel{+}= k\, m_g (y_g - p_g), \quad r_a \mathrel{-}= k\, m_g (y_g - p_g). $$

The multiplier $m_g$ is the familiar autocorrelation-corrected margin multiplier. At a season boundary every rating is
shrunk toward its conference mean $\bar r_c$ (NCAAM; toward 1500 where no conference information is available, as in the NBA code path): $r_i \leftarrow \bar r_{c(i)} + \gamma (r_i - \bar r_{c(i)})$.
Teams first seen after the opening season start at $1500 - \text{new}$. $k$, $\text{hca}$, $\gamma$ and $\text{new}$ are tuned on
validation seasons only (`labs/basketball/tune.py`). Variants: `elo_wl` (win/loss only), `elo_mov`.

### 1.2 Tennis Elo (`labs/tennis/common.py`, TEN-E01; strong baseline `labs/tennis/phase3/elo3.py`, TEN-E11 onward)

Overall Elo with a decaying gain $K_i = k_0 / (n_i + 5)^{0.4}$ ($n_i$ matches played), a surface-specific Elo, and a blend
of the two with weight chosen on validation. The *strong* baseline used from Phase II is games-margin-aware (the update
uses the share of games won), has overall plus surface components, regression toward the mean after idle periods, and is
calibrated by a logistic link. It is tuned with the same search budget as any challenger (a coordinate search without grid
edges, `labs/tennis/phase3/search.py`). The auditor continued that search for 400 more evaluations and the test loss moved
by 0.0001 or less, so the baseline is converged.

### 1.3 Quarterback-aware Elo (football; `labs/football/features.py`, `phase2/games.py`, `phase3/team/elo_base.py`, NFL-E01, E10, E32)

Elo with a margin-of-victory multiplier and offseason regression; a quarterback term (draft-position prior for new
starters); adaptive home-field advantage. NFL-E32 retunes it on a wide grid with equal effort because the Phase II grids hit
their edges.

### 1.4 Elo as a fixed-gain filter (`labs/mathematics/phase3/lib/statespace.py: run_elo`)

For Phase III a general Elo is written as a Kalman-type update with constant gain, $h_a \mathrel{+}= K_a (y - m)$,
$h_b \mathrel{-}= K_b (y - m)$, $K_a = K\,(1 + c/(1 + n_a/n_0))$ so new entrants learn faster, and a season roll
$h \leftarrow \rho h$. Margin version $m = h_a - h_b + \text{hfa}$ (Gaussian), logistic version
$m = \sigma(h_a - h_b + \text{hfa})$. It is tuned by the same optimiser, window and objective (negative log-likelihood or CRPS)
as the Kalman filter it is compared with (MATH-E26..E30). This is the key point of fairness in that workstream: the
baseline is the same family of estimator, not a handicapped one.

## 2. Kalman and state-space models

All filters below predict before they update. Hyperparameters are estimated on training or validation seasons by type-II
maximum likelihood (maximising the prequential predictive likelihood, i.e. the Kalman innovations likelihood) unless stated.
Priors on hyperparameters are flat on the transformed scale (log or logit).

### 2.1 Local-level model (`mathematics/phase3/lib/statespace.py: local_level_filter/mle/em`)

$$ \theta_t = \theta_{t-1} + w_t,\; w_t \sim N(0, q); \qquad y_t = \theta_t + e_t,\; e_t \sim N(0, r). $$

Closed-form filter with exact likelihood; $(q,r)$ by Nelder-Mead maximum likelihood or EM with the Rauch-Tung-Striebel
smoother (monotone likelihood). Verified in the audit against a dense-matrix Gaussian likelihood to $10^{-12}$.

### 2.2 Gaussian dynamic-strength rating filter (`run_gaussian`; MATH-E16..E19, MATH-E25..E31, E41..E44)

Team $k$ has latent strength $h_k$. For a game between $a$ (home) and $b$:

$$ y_g \sim N\big(h_a - h_b + \text{hfa}\cdot \text{home}_g,\; r\big), \qquad
h_k \leftarrow h_k + w,\; w\sim N(0,q) \text{ per game played}. $$

At a team's first game of a season, $h_k \leftarrow \rho h_k$ and $P_k \leftarrow \rho^2 P_k + \tau$ (offseason regression and
added variance). An unseen entity starts at $h=0$, $P=p_0$, which is a hierarchical prior with its own variance. The
update is the exact Gaussian update on the diagonal (assumed-density) covariance: with $S = P_a + P_b + r$ the gains are
$P_a/S$ and $P_b/S$. Hyperparameters $(q, r, \text{hfa}, \rho, \tau, p_0)$ are fitted by type-II ML over the estimation
window. The filter nests $q=0$ (static within season, `kf_seasonal`), so it is fitted from two starts and the better is kept.

*Approximation.* The default is the **diagonal** filter, which ignores cross-covariances between teams. A full-covariance
version exists (`full_cov=True`) and the audit verified it against an independent dense Kalman reference to $10^{-14}$, but
the experiments used the diagonal form; on an 8-team test the diagonal form differed from the exact filter by up to 1.2 points
in the mean and 4.8 in the variance. (The metadata of MATH-E26 mentions a full-covariance ablation that was not run.)

*Parameter uncertainty (MATH-E41..E44).* A Laplace approximation to the hyperparameter posterior,
$\theta \sim N(\hat\theta, H^{-1})$ with $H$ the finite-difference Hessian of the negative log marginal likelihood, 24 draws,
the filter rerun per draw, and an equal-weight Gaussian mixture scored with exact mixture CRPS.

*Result.* kf_dyn did not beat a tuned Elo by the pre-registered minimum in any sport (section 9; MATH-E26 NBA and E30 WTA Inconclusive, E27 to E29 Rejected). MATH-E31 reports Laplace standard errors for $q$ and a memory comparison; the audit found the lab's "memory in seasons" wording ignores the offseason shrink $\rho$, and on a like-for-like basis (weight carried across an offseason) the figures are NBA 0.07, NFL 0.25, ATP 0.35, WTA 0.42.

### 2.3 Logistic (extended-Kalman) rating filter (`run_logistic`; MATH-E29, E30)

Binary outcome $P(y=1) = \sigma(h_a - h_b + \text{hfa}\cdot\text{home})$ with the same random-walk and offseason structure. The update is extended-Kalman
on the pseudo-observation $(y-p)/(p(1-p))$ with noise $1/(p(1-p))$. The predictive probability integrates the state
uncertainty $V = P_a + P_b$ with the probit-style moment match

$$ p = \sigma\!\left(\frac{d}{\sqrt{1 + \pi V/8}}\right). $$

### 2.4 Hierarchical dynamic margin filter for NCAAM (`labs/basketball/phase3/ncaam/kf.py`; BB-E50, E51, E53..E55, E57, E58)

Exact Gaussian state space with **full covariance** (about 360 teams, about 1 s per season). State
$x = (\theta_1,\dots,\theta_n, h)$, team strengths in points per game and a home-advantage term $h$.

- *Observation:* $y_g = \theta_h - \theta_a + \text{hc}_g\, h + e_g$, $e_g \sim N(0, \sigma_g^2)$, with the innovation Huber-clipped at $\pm c$
  (a robust treatment of garbage time). All games on a date are updated jointly (batch Kalman) after being predicted.
- *Season prior:* $x_0 = A x_{\text{prev}}$ with $A = \rho I + (1-\rho)W$, where $W$ averages over the team's new conference;
  $\text{Cov}(x_0) = A S_{\text{prev}} A^\top + \tau_u^2 I + \tau_c^2 B$, with $B_{ij} = 1$ if teams share a conference.
  This is a conference-level hyperprior plus partial pooling. New teams have mean $-\text{new\_off}$ and variance $v_{\text{new}}$.
- *Drift:* each calendar day the diagonal variance grows by $q$ (home advantage by $q_h$).
- *Estimation:* hyperparameters by random search followed by local perturbation on rolling-origin validation log loss
  (`tune.py`), identical for every engine. 669 variants were tried (recorded as `n_variants_tried`).
- *Heads (`heads.py`):* the filter's margin signal $\mu$ and variance $v$ feed a calibrated predictive distribution
  $Y = a + b\mu + \sum_k c_k z_k + s\,\varepsilon$ with $s = \exp(g_0 + \sum_j g_j x_j)$ and $\varepsilon$ Normal, Student-$t_\nu$ or a
  two-component scale mixture $(1-\pi)N(0,1) + \pi N(0,\kappa^2)$ with $\pi = \sigma(d_0 + d_1 |m|/10)$; $P(\text{home win}) = P(Y>0)$.
  Parameters by maximum likelihood on earlier seasons only.

*Possession model (`kfp.py`; BB-E52, E56).* A KenPom-style variant with offence $o_t$ and defence $d_t$ in points per 100
possessions plus an independent pace filter:
$100\,\text{pts}_h/\text{poss} = L + o_h + d_a + \text{hc}\,h/2 + e$, $\text{poss} = L_p + p_h + p_a + e_p$; margin mean
$= \widehat{\text{pace}}\,(o_h + d_a - o_a - d_h + \text{hc}\,h)/100$ with state variance by the delta method. State dimension about 800.
It was tuned with a much smaller budget (9 versus 240 trials), which the audit notes.

### 2.5 NFL team state space (`labs/football/phase3/team/ssm.py`; NFL-E33..E39)

States (points scale): offence $o_T$ excluding the quarterback, defence $d_T$, quarterback $q_Q$, league mean $\mu$, home-field
advantage. Observations per game (home $h$, away $a$):

$$ \text{margin} = \text{hfa}\cdot\text{home} + (o_h + d_h + q_h) - (o_a + d_a + q_a) + e_m, $$
$$ \text{total} = 2\mu + (o_h - d_h + q_h) + (o_a - d_a + q_a) + e_t, $$

and optionally an offensive-EPA observation $x_i = \kappa (o_i - d_j + q_i) + e_x$ (NFL-E39). Weekly random walks per team
and quarterback; at season boundaries $x \leftarrow \rho x$ plus variance; a new quarterback has prior
$N(a_0 + a_1\,\text{draft feature},\, t_{q0}^2)$. Type-II ML by L-BFGS-B on the prequential likelihood of (margin, total);
about 250 active states and 2 s per pass. A P(starting QB) model (`qbcand.py`) mixes over starters (NFL-E34).

### 2.6 Tennis dynamic ability filter (`labs/tennis/phase3/dyn.py`; TEN-E17..E26)

Observation $P(\text{winner beats loser}) = \sigma(\kappa g \Delta)$ with
$\Delta = (\theta_w + \phi_{w,s}) - (\theta_l + \phi_{l,s})$, $\kappa = \kappa_5$ in best-of-five matches, $\phi_{p,s}$ a
surface offset $N(0, v_s)$ partially pooled toward overall ability, and the quasi-likelihood target
$y^* = 1 - \lambda(1 - \psi(\text{game share}))$ (so the game margin carries information; $\lambda = 0$ is pure win/loss).
Latent state per player: overall ability $\theta \sim N(m, v)$ with a random walk of variance $q_p$ per day,
$q_p = q\,e^{\eta\,\text{surprise}_p}$ (volatility), age-dependent drift, a variance and mean jump after more than 90 idle days
("rust") and a variance jump after a retirement. New players: $\theta_0 \sim N(e_0 + \beta_r(4.5 - \log \text{rank}), v_{\text{entry}})$.
Prediction integrates ability uncertainty with $g = 1/\sqrt{1 + \pi\kappa^2\sigma^2/8}$; update $m_c \mathrel{+}= s\, v_c \kappa g (y^* - p)$,
$v_c \mathrel{*}= 1 - v_c \kappa^2 g^2 p(1-p)$ (diagonal assumed-density). Tuned with the same search procedure, window and
evaluation budget as the tuned-Elo baseline. Component ablations exist for descriptive purposes (`ablate.py`).

An earlier Phase II model (`labs/tennis/phase2/model.py`; TEN-E11..E16) is a state-space filter on the logit of serve points
won, with a mean and a variance per skill, a random-walk drift between matches, a tournament (court-speed) effect and
match-day noise.

### 2.7 Dynamic hierarchical plate-appearance model for MLB (`labs/baseball/phase3/dynpa.py`; MLB-E25)

Outcome $y \in \{\text{out}, K, BB, 1B, 2B, 3B, HR\}$ is categorical with $\text{softmax}(0, \eta_1,\dots,\eta_6)$ (out is the
reference) and

$$ \eta_c = \text{league}_c(t) + a_c(\text{batter}, t) + a_c(\text{batter}\times\text{opp-hand}, t) + a_c(\text{pitcher}, t)
+ a_c(\text{pitcher}\times\text{bat-side}, t) + x^\top W_c. $$

Abilities are independent random walks on the log-odds scale, $a(t) = a(t-s) + e$, $e \sim N(0, q_c s)$ with $s$ in days;
platoon-split states have prior variance $\kappa v_{0c}$. Day-batched extended-Kalman / Newton assimilation: for each PA, component $k$
and channel $c$, with score $s_{ic} = y_{ic} - P_{ic}$, information $I_{ic} = P_{ic}(1-P_{ic})$ and total variance $V_{\text{tot},ic}$:
$m_k \leftarrow m_k + V_k \sum_i s_{ic}/(1 + V_{\text{tot},ic} I_{ic})$, $V_k \leftarrow V_k - V_k^2 \sum_i I_{ic}/(1 + V_{\text{tot},ic} I_{ic})$.
Batter and pitcher are updated jointly, so each is opponent-adjusted. Fixed effects $W$ (park, platoon side, home, times through
the order, pitch count, age, weather) are fitted by ridge-penalised multinomial maximum likelihood with the filter's
abilities as offsets, alternating (backfitting, two rounds). *Approximations:* day-batched updates ignore within-day
dependence; diagonal information ignores softmax coupling. About 1.9 million PAs.

## 3. Hierarchical and Bayesian methods actually used

| Method | Where | Form |
|---|---|---|
| Empirical-Bayes beta-binomial shrinkage | participation (`basketball/phase3/minutes/play.py`, BB-E19); batting rates (`baseball/phase2/rates.py`, replication LIT-016 REP-E20) | posterior mean of a Beta prior, $\text{eb} = (k + \tau p_0)/(n + \tau)$, $\tau = 6$ for player-by-status classes, computed chronologically |
| Gamma-Poisson local level | per-minute production (`basketball/phase3/perf/core.py`, BB-E29..E33) | Gamma$(S_1, S_2)$ state, update $S_1 \mathrel{+}= y$, $S_2 \mathrel{+}= e$, then discounting $S_1 \leftarrow \delta S_1 + (1-\delta)\nu\mu_g$, $S_2 \leftarrow \delta S_2 + (1-\delta)\nu$ toward a role-level mean $\mu_g$ |
| Beta-binomial filtered makes | free throws, 2P, 3P (BB-E29, E33) | same recursion on a Beta state |
| Ridge RAPM (Gaussian conjugate) | `basketball/phase3/lineup/rapm.py`, BB-E39..E42 | $y_k \mid \theta \sim N(x_k^\top\theta, \sigma^2/w_k)$, $y = 100\,\text{pts}/\text{poss}$ for one offence in one stint, $\theta_i \sim N(0,\tau^2)$, $\tau^2 = \sigma^2/\lambda$; MAP equals the posterior mean; exponentially weighted sufficient statistics |
| Box-prior RAPM (empirical Bayes) | same | prior mean $\theta_i \sim N(z_i^\top\gamma, \tau_{g(i)}^2)$ linear in box-score rates, position and experience; $\gamma$ by minutes-weighted ridge on the stage-1 estimates, one EM step |
| Kalman (mean-field) RAPM | same | $\theta_{i,t} = \theta_{i,t-1} + \delta(\text{exp}_i) + \eta$ on monthly stint data with diagonal posterior covariance; each month's refit uses only earlier months |
| Hierarchical Gaussian EM, crossed ratings, SRS, count Laplace | `mathematics/phase3/lib/hier.py` | ECM for $y = Xb + u_g + e$; crossed ratings $y = a_i - a_j + \text{hfa} + e$ with ridge posterior and EM variances; Poisson/NegBin with a random intercept by Laplace approximation. Unit-tested; **not used in an experiment** |
| Empirical-Bayes PA rates | `baseball/phase2/rates.py` (MLB-E15; shared by MLB-E08..E14) | pooling chain: fixed prior, trailing 365-day league rate, league by handedness, player overall, player versus other hand; strengths and half-lives tuned on validation; no back-fill from later days |
| Type-II ML and Laplace hyperposterior | state-space fits | section 2.2 |
| Hierarchical logistic for participation | `play.py` | $\text{logit}\,p_{it} = \alpha_{c(it)} + w_c\cdot\phi_{it}$ with class-specific slopes by report status; L2-penalised maximum likelihood (Gaussian prior on slopes, strength tuned on validation) |

Priors are Gaussian ridge priors, conjugate Beta/Gamma priors, or flat priors on transformed hyperparameters. Identifiability
notes the authors recorded: $p_0$ of the dynamic filter is weakly identified and hit its floor ($10^{-3}$) for NBA and NFL;
$q$ is identified from within-season changes and $\tau, \rho$ from offseasons.

## 4. Participation and minutes models

### 4.1 Participation (`play.py`; BB-E09 Phase II, BB-E19 Phase III)

$P(\text{player appears})$ is a hierarchical logistic by official report status class (unlisted-unsubmitted, unlisted-submitted,
Out, Doubtful, Questionable, Probable, Available) with class-specific slopes, plus empirical-Bayes rates for player-by-class,
player load management, back-to-back and team questionable behaviour (feature list `EBF`). For horizon $h$ before tip a
two-stage form $p_h = \sum_s T_h(s \mid \text{report at } h, x)\, P(\text{play} \mid s, x)$ is available, where $T_h$ is a
multinomial logit for the final status given the earlier report. The best performer (BB-E19) is a boosted learner on these
features. The audit found the gain is a *feature-engineering* gain; the hierarchical shrinkage itself contributes about $-0.0020$
log loss, below the pre-registered minimum of 0.005.

### 4.2 Minutes (`minutes.py`; BB-E20, E21)

For minutes $Y_{ig}$ in $(0, 60)$, $z = \text{logit}(Y/60)$.

1. Own-role level $\mu_{0i}$ from a ridge regression on the player's own history (Kalman role state, workload, rest).
2. Team-level conservation: a slack $b_g$ solving
   $\sum_j p_j\, 60\, \sigma\big(\text{logit}(\mu_{0j}/60) + b_g\big) = T$ (Newton), so expected team minutes equal $T$ (about 240 plus overtime)
   and minutes flow to teammates when others are out, with saturation near the cap.
3. A two-regime logit-normal mixture,
   $z \mid \text{regime 1} \sim N(m_i, s_i^2)$, $z \mid \text{regime 2} \sim N(m_i - e^{d}, (s_i e^{c})^2)$,
   with $m_i = \beta\cdot x_i$, $\log s_i = \gamma\cdot x^s_i$, $\text{logit}\,\pi_i = \delta\cdot x^\pi_i$ (regime 2 is limited minutes,
   foul trouble or early exit). Penalised maximum likelihood with analytic gradients, L-BFGS.

*Result.* With the Phase II participation probability held fixed, the conservation mixture is **worse** than the Phase II
boosted baseline (BB-E20, the audit confirms +0.041); both minutes experiments are Inconclusive.

### 4.3 Unconditional versus conditional

Player distributions are reported both conditional on playing and unconditionally. The unconditional law is the exact
mixture $(1 - p_i)\,\delta_0 + p_i \cdot (\text{conditional})$ (`football/phase3/workload/model.py`, `basketball/phase3/perf/evalu.py`).
Prospective player records state which one they are.

## 5. Count and quantile distributions

- **Negative binomial (NegBin).** $\text{Var} = \mu + \alpha\mu^2$. Team runs (MLB-E02, E03: NegBin beat Poisson), player
  counts $y \sim \text{NB}(\text{mean} = m f \lambda, \phi_i)$ with $m$ minutes, $f = \exp(x'\beta)$ a multiplicative context
  factor (opponent allowance, pace, environment, home, rest, usage redistribution) and $\lambda$ the filtered
  Gamma-Poisson ability (BB-E29..E33).
- **Compound score distribution for NFL points** (`football/phase3/team/discrete.py`; NFL-E36):
  $X = 6 N_{td} + \sum_{i \le N_{td}} B_i + 3 N_{fg} + 2 N_{sf}$ with $N_{td} \mid Z \sim \text{NegBin}$, $N_{fg} \mid Z \sim \text{Poisson}$,
  $N_{sf} \sim \text{Bernoulli}$, extra-point outcomes $B_i \in \{0,1,2\}$, a field-goal share $f = \text{expit}(f_0 + f_1(\mu - 22)/5)$,
  and a shared game environment $Z = \exp(\tau\epsilon - \tau^2/2)$ integrated by 9-point Gauss-Hermite. Exact discrete margin and
  total pmfs follow by convolution. The motivation is that scores live on a lattice (3, 6, 7, 10, ...) which a Gaussian cannot
  represent.
- **Dirichlet-multinomial and multinomial-logit shares** for NFL opportunities (section 7.3).
- **Pmf scoring** for counts uses exact discrete CRPS, the log score and interval coverage (`apex.metrics.pmf_scores`).
- **Quantile forecasts** are evaluated with a level-width-weighted pinball loss (EVALUATION.md). Producers:
  *boosted quantile regression* (`qgb`, XGBoost, NFL-E12..E19, BB-E15), *Monte Carlo workload models* (`mc`),
  *empirical conditional quantiles around a shrunk-rate-times-opportunity baseline*, and the penalised additive quantile
  regression below.
- **Penalised additive quantile regression** (`mathematics/phase3/lib/quantile.py`; MATH-E34..E36).
  $\min_b \sum_i \rho_\tau(y_i - x_i b) + \lambda\, b^\top P b$ with $\rho_\tau$ the check loss; solved by the majorise-minimise IRLS of
  Hunter and Lange, $\rho_\tau(r) \le r^2/(4(|r_k| + \epsilon)) + (\tau - \tfrac12) r + c$, giving ridge-type normal equations.
  The additive form uses cubic B-spline (P-spline) blocks with a second-difference penalty. Quantile crossing is removed by
  rearrangement (sorting), which never increases pinball or CRPS loss.
- **Conformal recalibration** (`lib/conformal.py`; MATH-E39, E40): split-conformal level-wise shift
  $\delta_\tau$ = the $\lceil (n+1)\tau \rceil / n$ empirical quantile of $y - q_\tau$ on a calibration set; CQR width; multiplicative
  sigma scaling for Gaussians; a rolling online version using only earlier days.
- **Penalised-spline GAM** (`lib/gam.py`, statsmodels `GLMGam`) exists and is unused.

## 6. Copulas

- **Gaussian copula for counts** (`mathematics/phase3/lib/copula.py`). Margins $F_k$ (discrete). Estimation by the distributional
  transform $u = F(y-1) + V(F(y) - F(y-1))$, $V \sim U(0,1)$, then normal scores $z = \Phi^{-1}(u)$; the copula correlation is the
  correlation of the scores (the standard "jittered" estimator, slightly attenuated at low counts). Sampling
  $z \sim N(0,R)$, $y_k = F_k^{-1}(\Phi(z_k))$. Joint scores are sample-based (energy score).
- **Basketball** (`basketball/phase3/perf/copula.py`, `pra.py`): copula over (points, rebounds, assists, threes made) conditional on
  playing, correlation from randomised-PIT scores of training seasons by position group; used for points+rebounds+assists. The
  PRA copula experiment was not saved and is not reproducible from saved predictions (audit defect).
- **NFL** (NFL-E21): Gaussian copula between QB and top-receiver yardage exceedances with correlation from earlier seasons,
  compared with the product of marginals. Both are per-season constants, so the test only confirms positive dependence.
- **Team-volume frailty** in the NFL workload model (7.3) induces within-team dependence without a separate copula.

## 7. Simulators

### 7.1 Tennis point-to-match Markov chain (`labs/tennis/markov.py`; TEN-E05..E10, E13, MATH-E22..E24)

Under i.i.d. points (Barnett and Clarke 2005), with $p_A$ and $p_B$ the probabilities each player wins a point on their own
serve, the chain composes point, game, tie-break, set and match probabilities exactly. TEN-E09/E10 test the i.i.d. assumption
on Match Charting Project point data; MATH-E22/E23 add serve-skill uncertainty $\delta \sim N(0,\tau^2)$ on the serve gap,
integrated by quadrature. The auditor's finding: against a Platt-recalibrated raw simulator the uncertainty adds nothing
($+0.0003$ ATP, $-0.0001$ WTA), so it behaves as probability shrinkage for the match winner; its total-games distribution is a
real, unclaimed improvement (log score $-0.029$ ATP, $-0.025$ WTA versus an empirical lookup) that was not the pre-registered
primary. Set-score distributions (TEN-E23, E24) use the Barnett-Clarke chain too.

### 7.2 MLB run models (`labs/baseball/runs.py`, MLB-E02, E03; `phase2/players.py`, MLB-E08..E14; `phase3`, MLB-E20..E25)

Team runs: Poisson versus NegBin GLM (NegBin wins as a calibration fix, not as skill over the base rate for totals) and a
base-out Markov simulation for the shape. Starting-pitcher strikeouts: a workload pmf of batters faced (EWMA or boosted),
times a per-batter multinomial plate-appearance model over the projected lineup (MLB-E08, E20). Team hits with correlated game
simulation (MLB-E23).

### 7.3 NFL structural workload simulator (`labs/football/phase3/workload/model.py`; NFL-E23..E31)

Generative story for one team-game given pre-game information:

1. *Game script.* $(z_a, z_c) \sim N(0, [[1,\rho],[\rho,1]])$; volumes $V_{\text{att}} \sim \text{Poisson}(\mu_{\text{att}} e^{s_a z_a - s_a^2/2})$, likewise
   carries; team targets $T \sim \text{Binomial}(V_{\text{att}}, \tau)$.
2. *Availability.* $A_j \sim \text{Bernoulli}(p_{\text{play},j})$; a limited-role regime $\text{lim}_j \sim \text{Bernoulli}(q_{\text{lim},j})$.
3. *Shares.* Multinomial logit over available players plus an "other" bucket, score $s_j = x_j\cdot\beta + g\,\text{lim}_j$, so
   a teammate's absence redistributes mass through the softmax. Counts $n_j \mid T,\pi \sim \text{Dirichlet-multinomial}(T; \kappa\pi)$.
4. *Receptions.* Beta-binomial with a catch rate shrunk by quarterback and weather effects.
5. *Yards.* A sum over events of draws from the league per-event yardage pmf, **exponentially tilted** to the player's mean
   (heavy-tailed, skewed, discrete), with a team-game frailty $f_k = \exp(s_f z_k - s_f^2/2)$ (5-point Gauss-Hermite) shared by the team.
6. *Quarterback.* Attempts binomial in the volume, completions beta-binomial, yards tilted per completion.

The conditional-on-playing law forces $A_i = 1$ inside the softmax denominator. Result: the simulator lost to or tied a tuned
shrunk-rate-times-opportunity baseline on six of seven targets and was behind the Phase II models on all of them (section 9).

### 7.4 Rating-based game simulation for the terminal (`artifacts/export/sports/*.json`, `web/lib/sim`)

Simple forward simulators over rating differences, with documented kinds (`margin`, `tennis`, `runs`; PROTOCOL.md): margin
mean $= r_h - r_a + \text{hfa} + \sum \text{coef}\times\text{value}$, tennis serve-point probability
$= \text{tour\_spw}[s] + \text{serve}_A[s] - \text{return}_B[s]$, MLB runs as a product of multipliers with a NegBin draw.
These are interactive illustrations of the fitted models; they are not separate research claims.

## 8. Ensembling and recalibration

`labs/mathematics/recal_ensemble.py` (MATH-E01..E15): post-hoc recalibration and pooling of the labs' own win models, fitted
on validation rows only: Platt and isotonic recalibration, a log-opinion pool with non-negative fitted weights, a logistic stack,
and the beta-transformed linear pool of Ranjan and Gneiting (REP-E07). Findings: ensembles were reproduced but are too small for
the 0.002 threshold and are not significant after Holm; equal-weight pooling is clearly worse than the fitted pool.

## 9. What the evidence says about these models

The audited outcome is in [FINDINGS.md](FINDINGS.md). In one line each:

- Dynamic state-space ratings (MATH-E26..E30): reliably better than a *static-within-season* pooled model on NBA and NFL
  (about $-0.022$ CRPS), but not better than a *tuned Elo* by the pre-registered minimum in any sport. The tuned Elo is itself
  a fixed-gain filter.
- Tennis dynamic filter (TEN-E19, E20, E25): beats a converged Elo by 0.0035 to 0.0046 log loss; only E25 (ATP, 1996-99 out-of-era look) is Replicated, E19 and E20 are Inconclusive (Holm 0.20 and 0.13) and the WTA out-of-era look is null; the stack with the logistic
  adds nothing (TEN-E17, E18).
- NCAAM hierarchical filter (BB-E50, E57): $-0.0075$ versus tuned Elo, but $-0.0011$ [$-0.0023$, $+0.0001$] versus the Phase I logistic model, which is the stronger simple baseline (E50 Inconclusive; E57 Replicated with caveats on the tuned-Elo comparison only; shadow recording only).
- RAPM and lineup synergy (BB-E39..E46): no gain at game level over a tuned with-or-without-player baseline.
- NFL state space, compound score and structural workload (NFL-E23..E39): Rejected or Inconclusive throughout; the NFL-E36 key-number reweighting ($-0.1266$ log score, exploratory, fitted on 2008-2017) is a recalibration of the Gaussian's blindness to the score lattice, not a gain from the compound model.
- Conformal recalibration (MATH-E39, E40): no gain; the pooled $-0.99\%$ for E40 is a pooling artefact (experiment-level $-0.14\%$, Inconclusive).
- Hierarchical participation features (BB-E19): $-0.0129$ vs Phase II xgb but only $-0.0020$ vs a boosted baseline with the same features and no empirical-Bayes terms.
- Hierarchical participation features (BB-E19): Replicated as a feature-engineering gain (shadow recording only).
- MLB dynamic PA model (MLB-E25): equal to the Phase II multinomial ($-0.0002$, interval includes 0).
