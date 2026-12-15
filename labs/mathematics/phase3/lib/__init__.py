"""APEX Phase III mathematics library (numpy/scipy/statsmodels/sklearn only; no new dependencies).

Modules
  statespace  local-level Kalman filter (MLE and EM for innovation variance); multi-team dynamic rating filters
              (Gaussian margin / logistic win), Elo family, MLE fitting, Laplace posterior over hyperparameters.
  hier        hierarchical Gaussian (EM), crossed random-effect ratings (EM, ridge-equivalent), hierarchical
              Poisson/NegBin random intercepts (Laplace approximation, Laplace-marginal-likelihood variance).
  copula      Gaussian copula for discrete margins (distributional-transform estimation, sampling, scores).
  quantile    linear / additive (P-spline) penalised quantile regression by IRLS, monotone enforcement, boosted wrapper.
  conformal   split conformal level-wise recalibration of quantile forecasts, CQR intervals, scale conformal for
              Gaussian forecasts, rolling (adaptive) variant.
  gam         penalised-spline GAM (statsmodels GLMGam) with CV choice of penalty.
  mc          Monte Carlo helpers: CRPS from samples, Gaussian-mixture CRPS (closed form), pinball, quantiles of
              samples via apex.metrics, MC standard errors, parameter-uncertainty mixtures.
"""
