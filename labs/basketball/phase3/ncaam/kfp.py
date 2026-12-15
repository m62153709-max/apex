"""Possession-based hierarchical state-space model (KenPom style, exact Gaussian filter with full covariance).

Efficiency filter, state x = (o_1..o_n, d_1..d_n, h, L), o_t offence / d_t defence (points per 100 possessions vs average;
positive d = bad defence), h home advantage (per 100 poss), L league mean efficiency:
  100*pts_h/poss = L + o_h + d_a + hc*h/2 + e,    100*pts_a/poss = L + o_a + d_h - hc*h/2 + e',  e ~ N(0, sig_e^2) (Huber-clipped)
Pace filter (independent block): poss = Lp + p_h + p_a + e_p, e_p ~ N(0, sig_p^2).
Priors per block (o, d, p): season boundary  x0 = A x_prev, A = rho I + (1-rho) W (conference-mean shrinkage over the new
conference), Cov = A S A' + tau_u^2 I + tau_c^2 B (conference hyperprior); new teams mean -new_off (o,d: o=-new_off, d=+new_off).
Drift: per calendar day diag += q (o,d) and q_p (pace).
Forecast: pace_hat = Lp + p_h + p_a;  margin mean = pace_hat * (o_h + d_a - o_a - d_h + hc*h)/100;
  state variance by the delta method; total mean = pace_hat*(2L + o_h + d_a + o_a + d_h)/100.
Cost: O(N^2 m), N=2n+2~800, m~200 per date: ~2 s per season."""
import numpy as np
import pandas as pd

DEF = dict(rho=0.75, tau_u=2.5, tau_c=1.5, q=0.004, sig_e=14.0, clip=40.0, new_off=3.0, v_new=36.0, h0=6.0, q_h=2e-4, v_h=2.0,
           rho_p=0.8, tau_up=1.5, tau_cp=1.0, q_p=0.003, sig_p=5.0, new_off_p=0.0, v_new_p=16.0, drift_cap=21)


def _prior_block(ids, prev, cvec, B, rho, tau_u, tau_c, new_mean, v_new, base_var):
    n = len(ids)
    if prev is None:
        return np.zeros(n), (tau_u ** 2 + base_var) * np.eye(n) + tau_c ** 2 * B, np.zeros(n, bool)
    pids, pm, pC = prev
    ppos = {t: i for i, t in enumerate(pids)}
    cont = np.array([t in ppos for t in ids])
    ci = np.flatnonzero(cont)
    src = np.array([ppos[ids[i]] for i in ci])
    m = len(ci)
    cc = cvec[ci]
    W = np.zeros((m, m))
    for a in range(m):
        mem = (cc == cc[a]) if cc[a] >= 0 else np.zeros(m, bool)
        if mem.any():
            W[a, mem] = 1.0 / mem.sum()
        else:
            W[a, a] = 1.0
    A = rho * np.eye(m) + (1 - rho) * W
    mc = A @ pm[src]
    mc -= mc.mean()
    mean = np.zeros(n)
    C = np.zeros((n, n))
    mean[ci] = mc
    C[np.ix_(ci, ci)] = A @ pC[np.ix_(src, src)] @ A.T
    ni = np.flatnonzero(~cont)
    mean[ni] = new_mean
    C[ni, ni] = v_new
    cf = cont.astype(float)
    C += tau_u ** 2 * np.diag(cf) + tau_c ** 2 * B
    return mean, C, ~cont


def run(g: pd.DataFrame, P: dict = None, until_season: int = None):
    P = {**DEF, **(P or {})}
    n_all = len(g)
    cols = ("mu", "v", "tot", "pace", "effd", "gp_h", "gp_a", "new_h", "new_a", "hca", "vpace")
    out = {k: np.full(n_all, np.nan) for k in cols}
    hid, aid = g.home_id.to_numpy(), g.away_id.to_numpy()
    done, neutral = g.completed.to_numpy(bool), g.neutral.to_numpy(bool)
    hs, as_ = g.home_score.to_numpy(float), g.away_score.to_numpy(float)
    poss = g.poss.to_numpy(float)
    season = g.season.to_numpy()
    hconf, aconf = g.home_conference_id.to_numpy(float), g.away_conference_id.to_numpy(float)
    dates = pd.to_datetime(g.date_et).to_numpy()
    prev_o = prev_d = prev_p = None
    prev_g = (np.array([P["h0"], 106.0]), np.diag([P["v_h"], 9.0]))      # (h, L) mean, cov
    prev_gp = (68.0, 4.0)
    for s in np.unique(season):
        if until_season is not None and s > until_season:
            break
        rows = np.flatnonzero(season == s)
        ids = np.unique(np.concatenate([hid[rows], aid[rows]]))
        n = len(ids)
        pos = {t: i for i, t in enumerate(ids)}
        conf = {}
        for r in rows:
            if np.isfinite(hconf[r]):
                conf[hid[r]] = hconf[r]
            if np.isfinite(aconf[r]):
                conf[aid[r]] = aconf[r]
        cvec = np.array([conf.get(t, -1) for t in ids])
        B = ((cvec[:, None] == cvec[None, :]) & (cvec[:, None] >= 0)).astype(float)
        first = prev_o is None
        mo, Co, isnew = _prior_block(ids, prev_o, cvec, B, P["rho"], P["tau_u"], P["tau_c"], -P["new_off"], P["v_new"], 20.0)
        md, Cd, _ = _prior_block(ids, prev_d, cvec, B, P["rho"], P["tau_u"], P["tau_c"], P["new_off"], P["v_new"], 20.0)
        mp, Cp, _ = _prior_block(ids, prev_p, cvec, B, P["rho_p"], P["tau_up"], P["tau_cp"], P["new_off_p"], P["v_new_p"], 6.0)
        N = 2 * n + 2
        mean = np.concatenate([mo, md, prev_g[0]])
        cov = np.zeros((N, N))
        cov[:n, :n], cov[n:2 * n, n:2 * n] = Co, Cd
        cov[2 * n:, 2 * n:] = prev_g[1] + np.diag([0.2, 0.05])
        mpace = np.concatenate([mp, [prev_gp[0]]])
        cpace = np.zeros((n + 1, n + 1))
        cpace[:n, :n] = Cp
        cpace[n, n] = prev_gp[1] + 0.05
        gp = np.zeros(n, int)
        last = None
        order = rows[np.argsort(dates[rows], kind="stable")]
        di = pd.Series(dates[order]).groupby(dates[order]).indices
        for d_, loc in sorted(di.items()):
            idx = order[loc]
            if last is not None:
                dd = min((d_ - last) / np.timedelta64(1, "D"), P["drift_cap"])
                ar = np.arange(2 * n)
                cov[ar, ar] += P["q"] * dd
                cov[2 * n, 2 * n] += P["q_h"] * dd
                ap = np.arange(n)
                cpace[ap, ap] += P["q_p"] * dd
            last = d_
            hi = np.array([pos[hid[r]] for r in idx])
            ai = np.array([pos[aid[r]] for r in idx])
            hc = np.where(neutral[idx], 0.0, 1.0)
            m_ = len(idx)
            # pace prediction (sparse gathers)
            pace = mpace[n] + mpace[hi] + mpace[ai]
            Pp = cpace[:, hi] + cpace[:, ai] + cpace[:, [n]]               # (n+1, m) = C Hp'
            vpace = Pp[hi, np.arange(m_)] + Pp[ai, np.arange(m_)] + Pp[n, :]
            H_, L_ = 2 * n, 2 * n + 1
            ch = (hc / 2)[None, :]
            # columns of C H' for home-eff rows, away-eff rows
            CHh = cov[:, hi] + cov[:, n + ai] + ch * cov[:, [H_]] + cov[:, [L_]]
            CHa = cov[:, ai] + cov[:, n + hi] - ch * cov[:, [H_]] + cov[:, [L_]]
            eh = mean[hi] + mean[n + ai] + hc / 2 * mean[H_] + mean[L_]
            ea = mean[ai] + mean[n + hi] - hc / 2 * mean[H_] + mean[L_]
            effd = eh - ea
            CD = CHh - CHa                                                   # C D'
            r_ = np.arange(m_)
            vdiff = (CD[hi, r_] + CD[n + ai, r_] + (hc / 2) * CD[H_, :] + CD[L_, :]
                     - (CD[ai, r_] + CD[n + hi, r_] - (hc / 2) * CD[H_, :] + CD[L_, :]))
            mu = pace * effd / 100
            v = (pace / 100) ** 2 * vdiff + (effd / 100) ** 2 * vpace
            out["mu"][idx], out["v"][idx], out["pace"][idx], out["effd"][idx] = mu, v, pace, effd
            out["tot"][idx] = pace * (eh + ea) / 100
            out["gp_h"][idx], out["gp_a"][idx] = gp[hi], gp[ai]
            out["new_h"][idx], out["new_a"][idx] = isnew[hi], isnew[ai]
            out["hca"][idx] = mean[2 * n]
            out["vpace"][idx] = vpace
            ok = done[idx]
            if not ok.any():
                continue
            k = np.flatnonzero(ok)
            ps = np.where(np.isfinite(poss[idx][k]), poss[idx][k], pace[k])
            # --- pace update
            have = np.isfinite(poss[idx][k])
            Ppk = Pp[:, k]
            Sp = (Ppk[hi[k], np.arange(len(k))] + Ppk[ai[k], np.arange(len(k))] + Ppk[n, :])
            SP = np.zeros((len(k), len(k)))
            for_rows = np.arange(len(k))
            SP = Ppk[hi[k], :] + Ppk[ai[k], :] + Ppk[[n], :]
            SP = SP + np.diag(np.where(have, P["sig_p"] ** 2, 1e6))
            ip = np.clip(np.where(have, poss[idx][k] - pace[k], 0.0), -25, 25)
            Kp = np.linalg.solve(SP, Ppk.T).T
            mpace = mpace + Kp @ ip
            cpace = cpace - Kp @ Ppk.T
            cpace = (cpace + cpace.T) / 2
            # --- efficiency update (home rows then away rows)
            CH = np.hstack([CHh[:, k], CHa[:, k]])                             # (N, 2k)
            hk, ak, hck = hi[k], ai[k], hc[k]
            Ch_ = CH
            def Hrow_h(M):   # apply home-eff row operator to a (N, c) matrix -> (k, c)
                return M[hk] + M[n + ak] + (hck / 2)[:, None] * M[[H_]] + M[[L_]]
            def Hrow_a(M):
                return M[ak] + M[n + hk] - (hck / 2)[:, None] * M[[H_]] + M[[L_]]
            S = np.vstack([Hrow_h(CH), Hrow_a(CH)]) + P["sig_e"] ** 2 * np.eye(2 * len(k))
            yk = np.concatenate([100 * hs[idx][k] / ps, 100 * as_[idx][k] / ps])
            pred = np.concatenate([eh[k], ea[k]])
            inn = np.clip(yk - pred, -P["clip"], P["clip"])
            K = np.linalg.solve(S, CH.T).T
            mean = mean + K @ inn
            cov = cov - K @ CH.T
            cov = (cov + cov.T) / 2
            for j in k:
                gp[hi[j]] += 1
                gp[ai[j]] += 1
        prev_o = (ids, mean[:n].copy(), cov[:n, :n].copy())
        prev_d = (ids, mean[n:2 * n].copy(), cov[n:2 * n, n:2 * n].copy())
        prev_p = (ids, mpace[:n].copy(), cpace[:n, :n].copy())
        prev_g = (mean[2 * n:].copy(), cov[2 * n:, 2 * n:].copy())
        prev_gp = (mpace[n], cpace[n, n])
    return pd.DataFrame(out, index=g.index)
