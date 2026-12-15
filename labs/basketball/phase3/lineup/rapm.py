"""RAPM estimators on stint observations (see obs.py for the design).

Likelihood (all models): y_k | theta ~ N(x_k' theta, sigma^2 / w_k), y = 100 * pts / poss for one offence in one stint,
w = possessions, x_k = [offence player dummies (5), defence player dummies (5), home-offence sign, intercept].
 M1 ridge        : theta_i ~ N(0, tau^2) i.i.d. (offence and defence coefficients), tau^2 = sigma^2 / lam; exponentially weighted
                   (half-life hl months) sufficient statistics; MAP = posterior mean (Gaussian conjugate).
 M2 BPM-prior    : theta_i ~ N(z_i' gamma, tau_g(i)^2): prior mean linear in box-score rates / position / experience (empirical Bayes,
                   gamma by minutes-weighted ridge regression on the stage-1 estimates, one EM step), group-specific precision.
 M3 Kalman (mean-field): theta_i,t = theta_i,t-1 + delta(exp_i) + eta, eta ~ N(0, q_month (+ q_season at season turn)
                   (+ kappa*q_month for returning players)); sequential Gaussian update on monthly stint data with a diagonal
                   (mean-field) posterior covariance, so cost is one inverse of the active block per month.
All refits for month m use only stints of months strictly before m."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from labs.basketball.phase3.lineup import boxfeat as BF

FIX = 1e-6  # tiny penalty on the two unpenalised columns


def months_of(mo):
    return pd.period_range(min(mo), max(mo), freq="M").strftime("%Y-%m").tolist()


class Data:
    def __init__(self, blob):
        self.ids = blob["ids"]
        self.P = len(self.ids)
        self.X, self.y, self.w, self.meta, self.mo = blob["X"], blob["y"], blob["w"], blob["meta"], blob["monthly"]
        self.months = months_of(self.mo)
        self.pos = {a: i for i, a in enumerate(self.ids)}
        self.sigma2 = float(sum(v["swy2"] - v["swy"] ** 2 / v["sw"] for v in self.mo.values()) / sum(len(v["idx"]) for v in self.mo.values()))

    def stats(self, m, hl):
        """decayed (G, b) from months strictly before m (recursion); hl=None means no decay"""
        raise NotImplementedError


def decayed_states(D, hl):
    """yield (month, G, b) with exponentially decayed sums of months strictly before the month."""
    d = 1.0 if hl is None else 0.5 ** (1.0 / hl)
    n = 2 * D.P + 2
    from scipy.sparse import csr_matrix
    G = csr_matrix((n, n))
    b = np.zeros(n)
    for m in D.months:
        yield m, G, b
        if m in D.mo:
            G = d * G + D.mo[m]["G"]
            b = d * b + D.mo[m]["b"]
        else:
            G, b = d * G, d * b


def solve_ridge(G, b, lam, prior=None, mult=None, want_sd=False, sigma2=None):
    """Posterior mean of (G + pen) theta = b + pen * prior over active columns; unpenalised last two columns."""
    n = G.shape[0]
    diag = G.diagonal()
    act = np.flatnonzero(diag > 0)
    act = np.union1d(act, [n - 2, n - 1])
    Ga = G[act][:, act].toarray()
    pen = np.full(len(act), lam, dtype=float)
    if mult is not None:
        pen[:-2] *= mult[act[:-2]]
    pen[-2:] = FIX
    pm = np.zeros(len(act)) if prior is None else prior[act].astype(float)
    pm[-2:] = 0.0
    A = Ga + np.diag(pen)
    c = cho_factor(A, lower=True, check_finite=False)
    th_a = cho_solve(c, b[act] + pen * pm, check_finite=False)
    theta = np.zeros(n) if prior is None else prior.astype(float).copy()
    theta[act] = th_a
    sd = None
    if want_sd:
        inv = cho_solve(c, np.eye(len(act)), check_finite=False)
        sd = np.full(n, np.sqrt(sigma2 / lam))
        sd[act] = np.sqrt(np.maximum(np.diag(inv), 0) * sigma2)
    return theta, sd, act


def ridge_path(D, lam, hl, only=None):
    """M1: month -> theta."""
    out = {}
    for m, G, b in decayed_states(D, hl):
        if G.nnz == 0 or (only is not None and m not in only):
            continue
        out[m], _, _ = solve_ridge(G, b, lam)
    return out


def hold_loss(D, path, months, base_path=None):
    """Weighted MSE of next-month stint observations. months: iterable of months to score."""
    num = den = 0.0
    for m in months:
        if m not in D.mo or m not in path:
            continue
        idx = D.mo[m]["idx"]
        pred = D.X[idx] @ path[m]
        r = D.y[idx] - pred
        num += float((D.w[idx] * r * r).sum())
        den += float(D.w[idx].sum())
    return num / den


# ---------------------------------------------------------------- BPM prior
FEATS = ["points", "field_goals_attempted", "free_throws_attempted", "three_point_field_goals_made", "offensive_rebounds",
         "defensive_rebounds", "assists", "steals", "blocks", "turnovers", "fouls"]


class Box:
    def __init__(self, blob, D):
        self.ath, self.first, self.cols, self.out = blob
        self.D = D
        self.row = {int(a): i for i, a in enumerate(self.ath)}
        self.cache = {}

    def z(self, m):
        """Design matrix Z (P x k) for all rated players at month m (rows aligned with D.ids) and minutes."""
        if m in self.cache:
            return self.cache[m]
        f = BF.features(m, self.ath, self.first, self.cols, self.out)
        sel = [self.row.get(int(a), -1) for a in self.D.ids]
        has = np.array([s >= 0 for s in sel])
        sel = np.maximum(sel, 0)
        F = f.iloc[sel]
        R = F[FEATS].to_numpy(float)
        ok = has & (F["min"].to_numpy() > 200)
        mu, sd = (R[ok].mean(0), R[ok].std(0) + 1e-9) if ok.sum() > 30 else (R.mean(0), R.std(0) + 1e-9)
        Rz = (R - mu) / sd
        pos = F["pos"].to_numpy()
        e = F["exp"].to_numpy(float)
        Z = np.column_stack([np.ones(len(F)), Rz, pos == "G", pos == "C", (e - 6) / 4, ((e - 6) / 4) ** 2])
        Z[~has] = 0
        Z[~has, 0] = 1
        grp = np.where(pos == "G", 0, np.where(pos == "F", 1, 2))
        res = (Z, F["min"].to_numpy(float) * has, grp, e, F["gap"].to_numpy(float))
        self.cache[m] = res
        return res


def bpm_prior_path(D, box, lam1, lam2, hl, gam_ridge=5.0, group_prec=True, iters=1, only=None):
    """M2. Stage 1: plain ridge theta1 (lam1). gamma by minutes-weighted ridge regression of theta1 on Z (offence and defence
    separately). Stage 2: ridge with prior mean Z gamma and penalty lam2 * s_g (group precision multiplier)."""
    P = D.P
    out, pri, sdp = {}, {}, {}
    for m, G, b in decayed_states(D, hl):
        if G.nnz == 0 or (only is not None and m not in only):
            continue
        th1, _, act = solve_ridge(G, b, lam1)
        Z, mins, grp, e, gap = box.z(m)
        gd = G.diagonal()
        wgt = np.maximum(gd[:P], gd[P:2 * P])
        prior = np.zeros(2 * P + 2)
        mult = np.ones(2 * P + 2)
        th = th1
        for _ in range(iters):
            for half in (0, 1):
                sl = slice(half * P, (half + 1) * P)
                t = th[sl]
                sel = wgt > 0
                Zs, ts, ws = Z[sel], t[sel], np.sqrt(wgt[sel] / (wgt[sel] + 200.0))
                A = (Zs * ws[:, None]).T @ (Zs * ws[:, None]) + gam_ridge * np.eye(Z.shape[1])
                gam = np.linalg.solve(A, (Zs * ws[:, None]).T @ (ts * ws))
                prior[sl] = Z @ gam
                if group_prec:
                    r = (t - prior[sl])[sel]
                    for g in range(3):
                        s = sel[sel] & (grp[sel] == g)
                        v = np.average(r[s] ** 2, weights=wgt[sel][s]) if s.sum() > 10 else np.average(r ** 2, weights=wgt[sel])
                        mult[sl][grp == g] = 1.0 / max(v, 1e-6)
                    mm = mult[sl]
                    mm /= np.average(mm[sel], weights=wgt[sel])
                    mult[sl] = np.clip(mm, 0.5, 2.0)
            th, _, _ = solve_ridge(G, b, lam2, prior=prior, mult=mult)
        out[m] = th
        pri[m] = prior
    return out, pri


# ---------------------------------------------------------------- Kalman (mean-field)
def kalman_path(D, box, tau0, q_month, q_season, drift, kappa, prior_path=None, ret_gap=3.0, until=None):
    """M3. State mean/variance per column. Returns month -> (mean, var) as predicted for that month."""
    P = D.P
    n = 2 * P + 2
    s2 = D.sigma2
    mean = np.zeros(n)
    var = np.full(n, tau0 ** 2)
    var[-2:] = 1e4
    seen = np.zeros(n, bool)
    out, vout = {}, {}
    prev_season = None
    for k, m in enumerate(D.months):
        if until is not None and m > until:
            break
        season = int(m[:4]) + (1 if int(m[5:7]) >= 8 else 0)
        Zb, mins, grp, e, gap = box.z(m)
        # new players (not yet seen) enter with the box-informed prior mean when a prior path is supplied
        if prior_path is not None and m in prior_path:
            cand = ~seen
            cand[-2:] = False
            mean[cand] = prior_path[m][cand]
        # predict step (applies to players seen; unseen keep prior variance)
        if k > 0:
            pv = np.where(seen, q_month, 0.0)
            if prev_season is not None and season != prev_season:
                for half in (0, 1):
                    sl = slice(half * P, (half + 1) * P)
                    pv[sl][seen[sl]] += q_season
                    ex = e
                    mean[sl][seen[sl]] += drift * (np.clip(ex, 0, 14)[seen[sl]] - 6.0) / 6.0 * (1 if half == 0 else 1)
            if kappa > 0:
                for half in (0, 1):
                    sl = slice(half * P, (half + 1) * P)
                    ret = (gap >= ret_gap) & (gap < 90)
                    pv[sl][ret & seen[sl]] += kappa * q_month
            var = var + pv
        prev_season = season
        out[m] = mean.copy()
        vout[m] = var.copy()
        if m in D.mo:
            G, b = D.mo[m]["G"], D.mo[m]["b"]
            act = np.flatnonzero(G.diagonal() > 0)
            act = np.union1d(act, [n - 2, n - 1])
            Ga = G[act][:, act].toarray() / s2
            prec = 1.0 / var[act]
            A = Ga + np.diag(prec)
            c = cho_factor(A, lower=True, check_finite=False)
            mean[act] = cho_solve(c, b[act] / s2 + prec * mean[act], check_finite=False)
            inv_diag = np.diag(cho_solve(c, np.eye(len(act)), check_finite=False))
            var[act] = np.maximum(inv_diag, 1e-6)
            seen[act] = True
    return out, vout
