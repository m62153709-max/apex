"""Audit item 7: spot-check labs.mathematics.phase3.lib against independent references on synthetic data.
uv run python -m labs.audit.phase3_math.lib_check"""
import json, math
import numpy as np
from scipy.optimize import minimize
from labs.mathematics.phase3.lib import statespace as ss, quantile as Q, conformal as CF, mc
out = {}
rng = np.random.default_rng(0)
# 1. local level: filter loglik vs generic dense-matrix Gaussian likelihood; MLE and EM agree with truth
n = 400; q0, r0 = 0.3, 1.5
mu = np.cumsum(rng.normal(0, math.sqrt(q0), n)); y = mu + rng.normal(0, math.sqrt(r0), n)
m0, p0 = float(y[0]), 50.0
ll_f = ss.local_level_filter(y, q0, r0, m0, p0)[-1]
# dense: y ~ N(m0 1, Sigma), Sigma_ts = p0 + q*(min(t,s)-... ) : state mu_0 ~ N(m0,p0) at t=0 (no q before first obs), mu_t = mu_0 + sum w
idx = np.arange(n)
S = p0 + q0 * np.minimum(idx[:, None], idx[None, :]) + r0 * np.eye(n)
sign, ld = np.linalg.slogdet(S); e = y - m0
ll_d = -0.5 * (ld + e @ np.linalg.solve(S, e) + n * math.log(2 * math.pi))
out["local_level_loglik_filter_vs_dense"] = [float(ll_f), float(ll_d)]
mle = ss.local_level_mle(y, m0=m0, p0=p0); em = ss.local_level_em(y, 1.0, 1.0, iters=2000, tol=1e-12, m0=m0, p0=p0)
out["mle"] = {k: float(v) for k, v in mle.items()}; out["em"] = {k: float(em[k]) for k in ("q", "r", "loglik")}
out["em_monotone"] = bool(np.all(np.diff(em["loglik_path"]) > -1e-8))
# 2. rating filter (full cov) vs independent dense Kalman reference with the same model (own code), tiny league
def ref_dense(i, j, y, home, season, n_t, prm):
    h = np.zeros(n_t); C = np.zeros((n_t, n_t)); last = -np.ones(n_t, int); mean, var = [], []
    for g in range(len(y)):
        for k in (i[g], j[g]):
            if last[k] < 0: h[k] = 0; C[k, :] = 0; C[:, k] = 0; C[k, k] = prm.p0
            elif last[k] != season[g]:
                T = np.eye(n_t); T[k, k] = prm.rho; h = T @ h; C = T @ C @ T.T; C[k, k] += prm.tau
            else: C[k, k] += prm.q
            last[k] = season[g]
        H = np.zeros(n_t); H[i[g]] = 1; H[j[g]] = -1
        m = H @ h + prm.hfa * home[g]; S_ = H @ C @ H + prm.r; K = C @ H / S_
        mean.append(m); var.append(S_); h = h + K * (y[g] - m); C = C - np.outer(K, K) * S_
    return np.array(mean), np.array(var)
nt, G = 8, 400
i = rng.integers(0, nt, G); j = (i + rng.integers(1, nt, G)) % nt; season = np.sort(rng.integers(0, 4, G)); home = np.ones(G)
yy = rng.normal(3, 10, G)
prm = ss.Params(q=0.2, r=100, hfa=2, rho=0.7, tau=3, p0=20)
mf, vf = ss.run_gaussian(i, j, yy, home, season, nt, prm, full_cov=True); mr, vr = ref_dense(i, j, yy, home, season, nt, prm)
md, vd = ss.run_gaussian(i, j, yy, home, season, nt, prm)
out["full_cov_vs_dense_reference_maxabs"] = [float(np.abs(mf - mr).max()), float(np.abs(vf - vr).max())]
out["diag_vs_exact_maxabs_mean_var"] = [float(np.abs(md - mr).max()), float(np.abs(vd - vr).max())]
# 3. Laplace: iid N(mu, s^2) with unknown (mu, log s): analytic Hessian diag(n/s^2, 2n)
x = rng.normal(1.0, 2.0, 500); nn = len(x)
f = lambda th: float(0.5 * np.sum(np.log(2 * np.pi) + 2 * th[1] + (x - th[0]) ** 2 / np.exp(2 * th[1])))
res = minimize(f, [0, 0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10})
cov, H = ss.laplace_hyper_posterior(f, res.x, eps=np.array([0.05, 0.05]))
s2 = np.exp(2 * res.x[1])
out["laplace_sd_numeric_vs_analytic"] = [[float(math.sqrt(cov[0, 0])), float(math.sqrt(s2 / nn))], [float(math.sqrt(cov[1, 1])), float(1 / math.sqrt(2 * nn))]]
# 4. recovery: logistic filter with truth q; Gaussian filter recovers q (one replicate each, NBA-sized)
def sim(q, kind, N=20, S=6, GP=500):
    h = rng.normal(0, 1 if kind == "l" else 4, N); a_, b_, y_, s_ = [], [], [], []
    for s in range(S):
        if s: h = 0.8 * h + rng.normal(0, 0.3 if kind == "l" else 2, N)
        for g in range(GP):
            a, b = rng.choice(N, 2, replace=False); h[a] += rng.normal(0, math.sqrt(q)); h[b] += rng.normal(0, math.sqrt(q))
            d = h[a] - h[b]
            y_.append(float(rng.random() < 1 / (1 + math.exp(-d))) if kind == "l" else d + rng.normal(0, 10)); a_.append(a); b_.append(b); s_.append(s)
    return np.array(a_), np.array(b_), np.array(y_), np.array(s_), N
a, b, yv, s_, N = sim(0.02, "l"); p, nl, _ = ss.fit_filter(a, b, yv, np.zeros(len(yv)), s_, N, kind="logistic", free=("q", "rho", "tau", "p0"), start=dict(q=0.01, rho=0.8, tau=0.1, p0=1.0), maxiter=200)
out["logistic_q_true_0.02_hat"] = p.q
a, b, yv, s_, N = sim(0.10, "g"); p, nl, _ = ss.fit_filter(a, b, yv, np.ones(len(yv)), s_, N, kind="gaussian", start=dict(q=0.05, r=90, hfa=0.0, rho=0.7, tau=2, p0=16), maxiter=250)
out["gaussian_q_true_0.10_hat"] = p.q; out["gaussian_r_true_100_hat"] = p.r
# 5. quantile / conformal / mixture CRPS
X = rng.normal(size=(3000, 2)); yq = 2 + X[:, 0] + (1 + 0.5 * np.abs(X[:, 1])) * rng.standard_t(6, 3000)
m = Q.AdditiveQuantile([0.1, 0.5, 0.9], smooth=[0], lam=30).fit(X, yq); Xt = rng.normal(size=(20000, 2)); yt = 2 + Xt[:, 0] + (1 + 0.5 * np.abs(Xt[:, 1])) * rng.standard_t(6, 20000)
qq = m.predict(Xt); out["qr_coverage_10_50_90"] = [float(np.mean(yt <= qq[:, k])) for k in range(3)]
Z = rng.normal(size=(200, 3)); yg = rng.normal(size=200)
mus = np.zeros((200, 1)) + 0.0; var = np.ones((200, 1))
from scipy.stats import norm
cr = mc.gaussian_mixture_crps(yg, mus, var); z = yg
out["mixture_crps_K1_vs_closed_form_maxabs"] = float(np.abs(cr - (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))).max())
S = rng.normal(size=(5, 4000)); out["crps_samples_vs_closed_form"] = float(np.abs(mc.crps_samples(np.zeros(5), S) - (2 * norm.pdf(0) - 1 / math.sqrt(math.pi))).max())
# conformal: static shift reaches nominal coverage on exchangeable data
yc = rng.normal(0, 1, 5000); qc = np.tile(norm.ppf([0.1, 0.5, 0.9]) * 0.7, (5000, 1)); d_ = CF.levelwise_shift(qc[:2500], yc[:2500], [0.1, 0.5, 0.9])
out["conformal_cov_after"] = [float(np.mean(yc[2500:] <= CF.apply_shift(qc[2500:], d_)[:, k])) for k in range(3)]
# rolling: leak check - perturbing y of day >= D leaves adjusted q of days <= D unchanged
dayv = np.sort(rng.integers(0, 60, 4000)); ym = rng.normal(size=4000); qm = np.tile(norm.ppf([0.1, 0.5, 0.9]), (4000, 1))
r0_ = CF.rolling_levelwise(qm, ym, dayv, [0.1, 0.5, 0.9], window=1500, min_cal=200); y2 = ym.copy(); y2[dayv >= 40] = rng.normal(5, 3, (dayv >= 40).sum())
r1_ = CF.rolling_levelwise(qm, y2, dayv, [0.1, 0.5, 0.9], window=1500, min_cal=200)
out["rolling_conformal_maxdiff_days_le_40"] = float(np.abs(r0_[dayv <= 40] - r1_[dayv <= 40]).max())
print(json.dumps(out, indent=1, default=float))
json.dump(out, open("labs/audit/phase3_math/lib_check.json", "w"), indent=1, default=float)
