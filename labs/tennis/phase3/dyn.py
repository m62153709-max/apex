"""Phase III Bayesian dynamic-ability filter (assumed-density / extended-Kalman, Glicko-style).

Observation: P(winner beats loser) = sigmoid(kappa * g * Delta), Delta = (theta_w + phi_w,s) - (theta_l + phi_l,s),
kappa = kappa5 for best-of-5 else 1.  Quasi-likelihood target y* = 1 - lam * (1 - psi(game share)) (lam=0: pure win/loss).
Latent state per player: overall theta ~ N(m, v) with random walk (var rate q_p per day, q_p = q*exp(eta*surprise_p)),
age-dependent drift, layoff ("rust") variance/mean jump after > 90 idle days, injury variance jump after a retirement;
surface offsets phi_{p,s} ~ N(0, vs_s) (partial pooling toward the overall ability) with their own random-walk.
New players: theta_0 ~ N(e0 + beta_r (4.5 - log rank), v_entry).
Prediction integrates ability uncertainty: g = 1/sqrt(1 + pi kappa^2 sigma^2 / 8) (probit approximation of E[sigmoid]).
Update per match: m_c += sign * v_c kappa g (y* - p); v_c *= 1 - v_c kappa^2 g^2 p (1-p) (diagonal ADF).
"""
import math

import numpy as np

HP0 = {"q": 2e-5, "qs": 2e-5, "v_entry": 1.0, "vs_h": 0.03, "vs_c": 0.04, "vs_g": 0.06, "kappa5": 1.1, "lam": 0.3,
       "eta": 0.0, "a_young": 0.0, "a_old": 0.0, "rust_var": 0.0, "rust_mean": 0.0, "ret_var": 0.0,
       "beta_r": 0.25, "e0": 0.0}
# switches for ablations: which structure is active
ALL_ON = {"unc": True, "surface": True, "vol": True, "age": True, "rust": True, "ret": True, "rankprior": True,
          "margin": True, "bo5": True}
LAYOFF = 90
PI8 = math.pi / 8


def run(A: dict, hp: dict, on: dict = ALL_ON, stop_season: int = 10 ** 9):
    """Single chronological pass. Returns dict of arrays oriented to the WINNER (mu, var, kappa) plus A-orientation."""
    n = A["n"]
    npl = A["nplayers"]
    m = [0.0] * npl; v = [-1.0] * npl; last = [0] * npl; age_f = [0.0] * npl
    sv = [1.0] * npl; flag_ret = [False] * npl
    ms = [[0.0] * 4 for _ in range(npl)]; vs_ = [[-1.0] * 4 for _ in range(npl)]; lasts = [[0] * 4 for _ in range(npl)]
    vs_cap = (hp["vs_h"], hp["vs_c"], hp["vs_g"], hp["vs_h"])
    q, qs, v_entry, kappa5, lam, eta = hp["q"], hp["qs"], hp["v_entry"], hp["kappa5"], hp["lam"], hp["eta"]
    a_young, a_old, rust_var, rust_mean, ret_var = hp["a_young"], hp["a_old"], hp["rust_var"], hp["rust_mean"], hp["ret_var"]
    beta_r, e0 = hp["beta_r"], hp["e0"]
    u_surf, u_vol, u_age, u_rust, u_ret, u_rank, u_marg, u_bo5, u_unc = (
        on["surface"], on["vol"], on["age"], on["rust"], on["ret"], on["rankprior"], on["margin"], on["bo5"], on["unc"])
    W, L, S, BO5, DAY, SH, RET = A["w"], A["l"], A["surf"], A["bo5"], A["day"], A["share"], A["ret"]
    out = {k: np.zeros(n) for k in ("mu", "var", "kap", "mu_o", "n_w", "n_l")}
    cnt = [0] * npl
    log = math.log

    def read(p, s, day, age, rank):
        if v[p] < 0:  # first appearance
            v[p] = v_entry
            m[p] = e0 + (beta_r * (4.5 - log(rank)) if u_rank else 0.0)
            last[p] = day
        dt = day - last[p]
        if dt > 0:
            qp = q * math.exp(eta * (sv[p] - 1.0)) if u_vol else q
            vp = v[p] + qp * dt
            if u_age:
                yrs = dt / 365.0
                m[p] += (a_young * min(max((25 - age) / 5, 0.0), 1.5) - a_old * min(max((age - 29) / 5, 0.0), 2.0)) * yrs
            if u_rust and dt > LAYOFF:
                vp += rust_var
                m[p] += rust_mean
            v[p] = min(vp, v_entry)
            last[p] = day
        if u_ret and flag_ret[p]:
            v[p] = min(v[p] + ret_var, v_entry)
            flag_ret[p] = False
        if u_surf:
            if vs_[p][s] < 0:
                vs_[p][s] = vs_cap[s]
                lasts[p][s] = day
            ds = day - lasts[p][s]
            if ds > 0:
                vs_[p][s] = min(vs_[p][s] + qs * ds, vs_cap[s])
                lasts[p][s] = day
            return m[p] + ms[p][s], v[p] + vs_[p][s]
        return m[p], v[p]

    for i in range(n):
        if A["season"][i] > stop_season:
            break
        w, l, s, day = W[i], L[i], S[i], DAY[i]
        mw, vw = read(w, s, day, A["age_w"][i], A["rank_w"][i])
        ml, vl = read(l, s, day, A["age_l"][i], A["rank_l"][i])
        mu, var = mw - ml, vw + vl
        kap = kappa5 if (BO5[i] and u_bo5) else 1.0
        g = 1.0 / math.sqrt(1.0 + PI8 * kap * kap * var) if u_unc else 1.0
        z = kap * g * mu
        p = 1.0 / (1.0 + math.exp(-z))
        out["mu"][i], out["var"][i], out["kap"][i] = mu, var, kap
        out["mu_o"][i] = m[w] - m[l]
        out["n_w"][i], out["n_l"][i] = cnt[w], cnt[l]
        # --- update ---
        ystar = 1.0
        if u_marg and lam > 0:
            ystar = 1.0 - lam * (1.0 - min(1.0, 0.5 + 3.0 * (SH[i] - 0.5)))
        err = ystar - p
        pq = p * (1 - p)
        kg = kap * g
        for pl, sign in ((w, 1.0), (l, -1.0)):
            vv = v[pl]
            m[pl] += sign * vv * kg * err
            v[pl] = max(vv * (1.0 - vv * kg * kg * pq), 1e-5)
            if u_surf:
                vv = vs_[pl][s]
                ms[pl][s] += sign * vv * kg * err
                vs_[pl][s] = max(vv * (1.0 - vv * kg * kg * pq), 1e-5)
            if u_vol:
                sur = (1 - p) / p if sign > 0 else p / (1 - p)
                sv[pl] = 0.9 * sv[pl] + 0.1 * min(sur, 5.0)
            cnt[pl] += 1
        if RET[i]:
            flag_ret[l] = True
    # orient to alphabetical player A
    sgn = np.where(A["a_is_w"], 1.0, -1.0)
    out["mu_A"], out["mu_o_A"] = out["mu"] * sgn, out["mu_o"] * sgn
    out["z_A"] = out["kap"] * out["mu"] * sgn / np.sqrt(1.0 + (PI8 * out["kap"] ** 2 * out["var"] if on["unc"] else 0.0))
    out["n_min"] = np.minimum(out["n_w"], out["n_l"])
    return out
