"""Hierarchical dynamic team-strength filter for NCAAM margins (exact Gaussian state space, full covariance).

Model (per season s, teams t=1..n, conference k(t) from the schedule):
  state   x = (theta_1..theta_n, h)         theta_t = team strength in points/game vs an average D-I team, h = home advantage
  prior   x_0 = A x_prev_season + noise;  A = rho*I + (1-rho)*W  (W averages over the NEW conference's continuing members)
          Cov(x_0) = A S_prev A' + tau_u^2 I + tau_c^2 B   (B_ij = 1 if same conference): conference-level hyperprior
          + partial pooling; teams new to the data: mean -new_off, var v_new (+ tau_c^2 B)
  drift   within season, each calendar day: diag Cov += q  (random walk), h: += q_h
  obs     y_g = theta_h - theta_a + hc_g * h + e_g,   e_g ~ N(0, sig_g^2); the innovation is Huber-clipped at +-c
          (garbage-time compression); all games of one date are updated jointly (batch Kalman) AFTER being predicted.
  predict mu_g, v_g = Var(theta_h - theta_a + hc*h) from the filter (strictly pre-game).
Cost O(n^2 m) per date (n~360, m~100): ~1 s per season.  Estimation of hyper-parameters: random + local search on
rolling-origin validation log loss (see tune.py).  Failure modes: Gaussian innovations (clip approximates robustness),
diagonal drift (no between-team drift correlation), global level unidentified (re-centred each season)."""
import numpy as np
import pandas as pd

DEF = dict(rho=0.75, tau_u=3.0, tau_c=2.0, q=0.01, q_h=1e-4, sig=11.0, sig_gap=0.0, clip=30.0, new_off=6.0, v_new=64.0,
           h0=3.5, v_h=1.0, hc_prev=1.0, drift_cap=21)


def _conf_maps(ids, conf):
    """conf: dict team -> conference id (or None)."""
    return np.array([conf.get(t, -1) for t in ids])


def run(g: pd.DataFrame, P: dict = None, until_season: int = None, keep_state: bool = False, cont: pd.DataFrame = None):
    """g sorted by tip. Returns DataFrame indexed like g with columns mu, v, gp_h, gp_a, new_h, new_a, th_h, th_a."""
    P = {**DEF, **(P or {})}
    n_all = len(g)
    out = {k: np.full(n_all, np.nan) for k in ("mu", "v", "gp_h", "gp_a", "new_h", "new_a", "th_h", "th_a", "hca")}
    hid, aid = g.home_id.to_numpy(), g.away_id.to_numpy()
    done, neutral = g.completed.to_numpy(bool), g.neutral.to_numpy(bool)
    margin = g.margin.to_numpy(float)
    season = g.season.to_numpy()
    hconf, aconf = g.home_conference_id.to_numpy(float), g.away_conference_id.to_numpy(float)
    dates = pd.to_datetime(g.date_et).to_numpy()
    cmap = {} if cont is None else {(int(r.season), int(r.team_id)): r.f_prev for r in cont.itertuples() if np.isfinite(r.f_prev)}
    fbar = {} if cont is None else cont.groupby("season").f_prev.mean().to_dict()
    prev = None   # (ids, mean, cov) of previous season posterior incl. hca as last element
    state_log = {}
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
        cvec = _conf_maps(ids, conf)
        B = ((cvec[:, None] == cvec[None, :]) & (cvec[:, None] >= 0)).astype(float)
        if P.get("no_conf", 0):          # ablation: no conference hyperprior, shrink to league mean
            cvec = np.full(n, -1)
            B = np.zeros((n, n))
        m0 = np.full(n + 1, 0.0)
        C0 = np.zeros((n + 1, n + 1))
        is_new = np.ones(n, bool)
        if prev is None:
            m0[:n] = 0.0
            C0[:n, :n] = (P["tau_u"] ** 2 + 25.0) * np.eye(n) + P["tau_c"] ** 2 * B
            m0[n] = P["h0"]
            C0[n, n] = P["v_h"]
            is_new[:] = False
        else:
            pids, pm, pC = prev
            ppos = {t: i for i, t in enumerate(pids)}
            cont = np.array([t in ppos for t in ids])
            is_new = ~cont
            ci = np.flatnonzero(cont)
            src = np.array([ppos[ids[i]] for i in ci])
            m = len(ci)
            # new-season conference membership among continuing teams
            W = np.zeros((m, m))
            cc = cvec[ci]
            for a in range(m):
                mem = (cc == cc[a]) if cc[a] >= 0 else np.zeros(m, bool)
                if mem.sum() > 0:
                    W[a, mem] = 1.0 / mem.sum()
                else:
                    W[a, a] = 1.0
            if P.get("no_conf", 0):
                W = np.full((m, m), 1.0 / m)
            A = P["rho"] * np.eye(m) + (1 - P["rho"]) * W
            pmc = pm[src]
            mc = A @ pmc
            mc = mc - mc.mean()
            Sc = pC[np.ix_(src, src)]
            Cc = A @ Sc @ A.T
            m0[ci] = mc
            C0[np.ix_(ci, ci)] = Cc
            ni = np.flatnonzero(~cont)
            m0[ni] = -P["new_off"]
            C0[ni, ni] = P["v_new"]
            C0[:n, :n] += P["tau_u"] ** 2 * np.eye(n) * cont[:, None] * cont[None, :] + P["tau_c"] ** 2 * B
            m0[n] = pm[-1]
            C0[n, n] = pC[-1, -1] + 0.05
        mean, cov = m0.copy(), C0.copy()
        dev0 = np.zeros(n)          # (I-W) prev mean for continuing teams: the part whose weight rho_t controls
        if prev is not None:
            dev0[ci] = pmc - W @ pmc
        c0diag = np.diag(C0).copy()
        fprev = np.array([cmap.get((int(s), int(t)), np.nan) for t in ids])
        gp = np.zeros(n, int)
        last_date = None
        order = rows[np.argsort(dates[rows], kind="stable")]
        di = pd.Series(dates[order]).groupby(dates[order]).indices
        for d_, loc in sorted(di.items()):
            idx = order[loc]
            if last_date is not None:
                dd = min((d_ - last_date) / np.timedelta64(1, "D"), P["drift_cap"])
                cov[np.arange(n), np.arange(n)] += P["q"] * dd
                cov[n, n] += P["q_h"] * dd
            last_date = d_
            hi = np.array([pos[hid[r]] for r in idx])
            ai = np.array([pos[aid[r]] for r in idx])
            hc = np.where(neutral[idx], 0.0, 1.0)
            mu = mean[hi] - mean[ai] + hc * mean[n]
            Ha = cov[:, hi] - cov[:, ai] + hc[None, :] * cov[:, [n]]       # (n+1, m) = C H'
            HCH = Ha[hi, :] - Ha[ai, :] + hc[None, :] * Ha[[n], :]          # (m, m)
            v = np.diag(HCH).copy()
            out["mu"][idx], out["v"][idx] = mu, v
            out["gp_h"][idx], out["gp_a"][idx] = gp[hi], gp[ai]
            out["new_h"][idx], out["new_a"][idx] = is_new[hi], is_new[ai]
            out["th_h"][idx], out["th_a"][idx] = mean[hi], mean[ai]
            out["hca"][idx] = mean[n]
            ok = done[idx]
            if ok.any():
                k = np.flatnonzero(ok)
                S = HCH[np.ix_(k, k)]
                sig2 = P["sig"] ** 2 * (1 + P["sig_gap"] * (mu[k] / 10.0) ** 2)
                S = S + np.diag(sig2)
                innov = np.clip(margin[idx][k] - mu[k], -P["clip"], P["clip"])
                Ak = Ha[:, k]
                K = np.linalg.solve(S, Ak.T).T
                mean = mean + K @ innov
                cov = cov - K @ Ak.T
                cov = (cov + cov.T) / 2
                for j in k:
                    gp[hi[j]] += 1
                    gp[ai[j]] += 1
                if cont is not None and P.get("rho_c", 0.0) != 0.0:
                    for t in np.unique(np.concatenate([hi[k], ai[k]])):
                        if gp[t] == 3 and np.isfinite(fprev[t]) and not is_new[t]:
                            rt = np.clip(P["rho"] + P["rho_c"] * (fprev[t] - fbar.get(int(s), np.nanmean(fprev))), 0.0, 1.0)
                            w = float(np.clip(cov[t, t] / c0diag[t], 0.0, 1.0))
                            mean[t] += w * (rt - P["rho"]) * dev0[t]
        prev = (ids, mean.copy(), cov.copy())
        if keep_state:
            state_log[s] = prev
    res = pd.DataFrame(out, index=g.index)
    return (res, state_log) if keep_state else res
