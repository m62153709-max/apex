"""Dynamic hierarchical multinomial plate-appearance model (Phase III, MLB-E25).

Observation: PA outcome y in {out,K,BB,1B,2B,3B,HR} ~ Categorical(softmax(0, eta_1..eta_6)), out = reference, with
    eta_c = league_c(t) + a_c(batter,t) + a_c(batter x opp-hand,t) + a_c(pitcher,t) + a_c(pitcher x bat-side,t) + x'W_c
Latent abilities a are independent random walks on the log-odds scale (local-level state space model):
    a(t) = a(t-s) + e,  e ~ N(0, q_c * s),  a(debut) ~ N(0, v0_c)          (s in calendar days)
The platoon-split states have prior variance kappa*v0_c (deviation of the split from overall ability).
Estimation: extended-Kalman / Newton assimilation of each day's PAs.  For PA i, component k, channel c
    score s_ic = y_ic - P_ic,  info I_ic = P_ic (1 - P_ic),  Vtot_ic = sum of the component variances of the PA
    m_k <- m_k + V_k * sum_i s_ic / (1 + Vtot_ic I_ic),   V_k <- V_k - V_k^2 * sum_i I_ic / (1 + Vtot_ic I_ic).
(a diagonal, day-batched Gaussian approximation; batter and pitcher are updated jointly so each is opponent-adjusted.)
Fixed effects W (park, platoon side, home, times through order, pitch count, age, weather/physics, optional Statcast
quality) are fitted by ridge-penalised multinomial maximum likelihood with the filter's abilities as offsets, and the
two stages are alternated (backfitting, two rounds).  Hyperparameters (v0, q per class; kappa) are tuned on
validation one-vs-rest log loss.  Cost: one filter pass over 1.9M PAs ~ 10-20 s, one fixed-effect fit ~ 1-3 min.
Failure modes: day-batched updates ignore within-day dependence; diagonal information ignores softmax coupling;
state means are not recentred (league drift is carried by the trailing league term).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from apex import PROCESSED, RAW
from labs.baseball.common import gameinfo, parks
from labs.baseball.phase2 import data as D
from labs.baseball.phase3 import corrected

OUT3 = PROCESSED / "mlb_p3"
C = D.C  # 7 classes, 0 = out
K = C - 1
RHO0, CF_RHO, CF_WIND = 1.2, -54.49, 0.0779  # ft per kg/m3, ft per mph (Phase I MLB-E07 train-block estimates)
CONST = np.array([0.491, 0.200, 0.080, 0.155, 0.045, 0.005, 0.024])


# ----------------------------------------------------------------------------------------------- data
def birth_years():
    fr = [pd.read_csv(RAW / "mlb" / "register" / f"people-{c}.csv", usecols=["key_retro", "birth_year"],
                      low_memory=False) for c in "0123456789abcdef"]
    r = pd.concat(fr).dropna()
    return dict(zip(r.key_retro.astype(str), r.birth_year.astype(int)))


def prep():
    """Corrected PA table with context, environment and age columns (cached)."""
    f = OUT3 / "pa_ctx.parquet"
    if f.exists():
        return pd.read_parquet(f)
    pa = corrected.plate_appearances()
    pa["bathand"] = pa.bathand.where(pa.bathand.isin(["L", "R"]), "R")
    pa["pithand"] = pa.pithand.where(pa.pithand.isin(["L", "R"]), "R")
    npit = pd.to_numeric(pa.nump, errors="coerce").fillna(4.0)
    pa["pc"] = (npit.groupby([pa.gid, pa.pitcher]).cumsum() - npit).astype(float)  # pitches thrown before this PA
    g = gameinfo().set_index("gid")
    pa["temp"] = pa.gid.map(g.temp)
    pa["wind_out"] = pa.gid.map(g.wind_out).fillna(0.0)
    pa["dome"] = (pa.gid.map(g.sky) == "dome").astype(float)
    pk = parks()
    pk = pk[["retro_park_id", "season", "elevation_ft"] + [c for c in pk.columns if c.endswith("_ft") and c != "elevation_ft"]]
    fence = pk[["left_line_ft", "left_ft", "left_center_ft", "center_ft", "right_center_ft", "right_ft", "right_line_ft"]]
    pk = pk.assign(fence=fence.mean(axis=1), cf=pk.center_ft).sort_values(["retro_park_id", "season"])
    out = []
    for s, d in pa.groupby("season"):
        p = pk[pk.season <= s].drop_duplicates("retro_park_id", keep="last").set_index("retro_park_id")
        out.append(pd.DataFrame({"elev": d.site.map(p.elevation_ft), "fence": d.site.map(p.fence)}, index=d.index))
    pa = pa.join(pd.concat(out))
    pa["elev"] = pa.elev.fillna(500.0)
    pa["fence"] = pa.fence.fillna(pa.fence.mean())
    pa["temp"] = np.where(pa.dome == 1, 72.0, pa.temp.fillna(70.0))
    pa.loc[pa.dome == 1, "wind_out"] = 0.0
    tk = (pa.temp - 32) * 5 / 9 + 273.15
    p_pa = 101325 * (1 - 2.25577e-5 * pa.elev * 0.3048) ** 5.25588
    pa["rho"] = p_pa / (287.058 * tk)
    by = birth_years()
    pa["bage"] = (pa.season - pa.batter.map(by)).fillna(28.0).clip(18, 45)
    pa["page"] = (pa.season - pa.pitcher.map(by)).fillna(28.0).clip(18, 45)
    cols = ["gid", "event_id", "batter", "pitcher", "batteam", "pitteam", "bathand", "pithand", "day", "season", "cls",
            "site", "date", "tto", "is_sp", "pit_bat", "home", "pc", "temp", "wind_out", "dome", "elev", "fence",
            "rho", "bage", "page", "pn"]
    pa = pa[cols].reset_index(drop=True)
    OUT3.mkdir(parents=True, exist_ok=True)
    pa.to_parquet(f)
    return pa


def league_logit(pa):
    """Trailing 365-day league class rates (strictly earlier days), as log-odds against `out`."""
    maxd = int(pa.day.max()) + 2
    cnt = np.zeros((maxd, C))
    np.add.at(cnt, (pa.day.to_numpy()[pa.pit_bat.to_numpy() == 0], pa.cls.to_numpy()[pa.pit_bat.to_numpy() == 0]), 1)
    cs = np.vstack([np.zeros(C), np.cumsum(cnt, 0)])
    d = np.arange(maxd)
    w = cs[d] - cs[np.maximum(d - 365, 0)]
    rate = (w + 3000 * CONST) / (w.sum(1, keepdims=True) + 3000)
    lg = np.log(rate[:, 1:] / rate[:, :1])
    return lg[pa.day.to_numpy()].astype(np.float64)


def carry_index(pa):
    """Physical distance margin (ft): extra carry from air density and tailwind minus fence distance (400 ft ref)."""
    return CF_RHO * (pa.rho.to_numpy() - RHO0) + CF_WIND * pa.wind_out.to_numpy() - (pa.fence.to_numpy() - 400.0)


def design(pa, env, fatigue=True, age=True, tto=True, sc=None, train=None):
    """Fixed-effect matrix. env: 'physics_park' | 'park_factor' | 'physics' | 'none'.  Returns (X, penalty, names)."""
    cols, pen, names = {}, {}, []

    def add(name, v, p=1e-3):
        cols[name], pen[name] = np.asarray(v, float), p

    add("const", np.ones(len(pa)), 0.0)
    add("home", pa.home)
    add("same_hand", (pa.bathand == pa.pithand))
    add("bat_L", pa.bathand == "L")
    add("pit_L", pa.pithand == "L")
    add("same_L", (pa.bathand == "L") & (pa.pithand == "L"))
    add("pit_bat", pa.pit_bat)
    add("is_sp", pa.is_sp)
    if tto:
        add("tto2", (pa.tto == 2) & (pa.is_sp == 1))
        add("tto3", (pa.tto >= 3) & (pa.is_sp == 1))
    if fatigue:
        pc = pa.pc.to_numpy() / 100.0
        add("pc", pc)
        add("pc2", pc ** 2)
        add("pc_sp", pc * pa.is_sp)
    if age:
        for r in ("b", "p"):
            a = (pa[r + "age"].to_numpy() - 28.0) / 5.0
            add(r + "age", a)
            add(r + "age2", a ** 2)
    if env in ("park_factor", "physics_park"):
        s = pd.get_dummies(pa.site).astype(float)
        for c in s.columns:
            add("site_" + c, s[c], 3.0)  # ridge: partial pooling of park effects to the league
    if env == "park_factor":
        add("temp", (pa.temp - 70) / 15)
        add("wind", pa.wind_out / 7)
        add("dome", pa.dome)
    if env in ("physics", "physics_park"):
        k = carry_index(pa) / 10.0
        add("carry", k)
        add("carry_hand", k * (pa.bathand == "L"))
    if sc is not None:
        for j in range(sc.shape[1]):
            add(f"sc{j}", sc[:, j])
    names = list(cols)
    X = np.column_stack([cols[n] for n in names]).astype(np.float32)
    return X, np.array([pen[n] for n in names]), names


# ----------------------------------------------------------------------------------------------- fixed effects
def _softmax_ref(eta):
    z = np.hstack([np.zeros((len(eta), 1)), eta])
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def probs(eta, binary=False):
    if not binary:
        return _softmax_ref(eta)
    p = 1 / (1 + np.exp(-eta))  # eta has C channels
    return p / p.sum(1, keepdims=True)


def fit_fe(X, off, y, tr, pen, binary=False, w0=None, maxiter=120):
    """Ridge multinomial (or independent-binary) ML of W given offsets. y: class codes."""
    m = X.shape[1]
    nch = off.shape[1]
    Xt, ot, yt = X[tr], off[tr], y[tr]
    n = len(Xt)
    Y = np.zeros((n, C))
    Y[np.arange(n), yt] = 1
    Yc = Y if binary else Y[:, 1:]

    def f(w):
        W = w.reshape(m, nch).astype(np.float32)
        eta = ot + (Xt @ W).astype(np.float64)
        if binary:
            p = 1 / (1 + np.exp(-eta))
            ll = -(Yc * np.log(np.clip(p, 1e-12, 1)) + (1 - Yc) * np.log(np.clip(1 - p, 1e-12, 1))).sum()
            g = p - Yc
        else:
            P = _softmax_ref(eta)
            ll = -np.log(np.clip(P[np.arange(n), yt], 1e-12, 1)).sum()
            g = P[:, 1:] - Yc
        gr = (Xt.T @ g.astype(np.float32)).astype(np.float64)
        Wd = W.astype(np.float64)
        ll += 0.5 * (pen[:, None] * Wd ** 2).sum()
        gr += pen[:, None] * Wd
        return ll / n, (gr / n).ravel()

    x0 = np.zeros(m * nch) if w0 is None else w0.ravel()
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "maxcor": 20})
    return r.x.reshape(m, nch)


# ----------------------------------------------------------------------------------------------- filter
class Index:
    """Integer entity codes for the filter."""
    def __init__(self, pa):
        self.b, self.bu = pd.factorize(pa.batter)
        self.p, self.pu = pd.factorize(pa.pitcher)
        self.bs = self.b * 2 + (pa.pithand == "L").to_numpy()
        self.ps = self.p * 2 + (pa.bathand == "L").to_numpy()
        self.day = pa.day.to_numpy()
        self.y = pa.cls.to_numpy()
        self.starts = np.searchsorted(self.day, np.arange(self.day.max() + 2))


def base_variance(pa, pitch=False):
    """Method-of-moments population variance of true log-odds ability per class (player-seasons 2015-2021)."""
    d = pa[pa.season <= 2021]
    key = "pitcher" if pitch else "batter"
    d = d[d.pit_bat == 0]
    g = d.groupby([key, "season"]).cls
    n = g.size()
    ok = n[n >= 150].index
    out = []
    for c in range(1, C):
        r = (d.cls == c).groupby([d[key], d.season]).mean().loc[ok]
        nn = n.loc[ok]
        pbar = float(np.average(r, weights=nn))
        vt = max(float(np.var(r)) - float(np.mean(pbar * (1 - pbar) / nn)), 1e-5)
        out.append(vt / (pbar * (1 - pbar)) ** 2)
    return np.array(out)


def run_filter(ix, off, v0b, v0p, qb, qp, kappa, onesided=False, binary=False, v0b_split=None):
    """Day-batched Kalman/Newton filter. off: (n,nch) offset (league + fixed effects).  Returns abilities A (n,nch),
    batter part Ab, pitcher part Ap, and final state dict."""
    n, nch = off.shape
    nb, npit = len(ix.bu), len(ix.pu)
    mb, vb = np.zeros((nb, nch)), np.tile(v0b, (nb, 1))
    msb, vsb = np.zeros((nb * 2, nch)), np.tile(kappa * v0b, (nb * 2, 1))
    mp, vp = np.zeros((npit, nch)), np.tile(v0p, (npit, 1))
    msp, vsp = np.zeros((npit * 2, nch)), np.tile(kappa * v0p, (npit * 2, 1))
    lb, lp = np.full(nb, -1), np.full(npit, -1)
    lsb, lsp = np.full(nb * 2, -1), np.full(npit * 2, -1)
    Ab, Ap = np.zeros((n, nch)), np.zeros((n, nch))
    Vtot = np.zeros((n, nch))

    def drift(v, last, idx, day, q):
        u = np.unique(idx)
        gap = np.where(last[u] >= 0, day - last[u], 0)
        v[u] += q[None, :] * gap[:, None]
        last[u] = day

    def step(eta, y):
        P = probs(eta, binary)
        if binary:
            Yc = np.zeros((len(y), C))
            Yc[np.arange(len(y)), y] = 1
            return Yc - (1 / (1 + np.exp(-eta))), (1 / (1 + np.exp(-eta))) * (1 - 1 / (1 + np.exp(-eta)))
        Yc = np.zeros((len(y), C))
        Yc[np.arange(len(y)), y] = 1
        return Yc[:, 1:] - P[:, 1:], P[:, 1:] * (1 - P[:, 1:])

    for d in range(len(ix.starts) - 1):
        a, b_ = ix.starts[d], ix.starts[d + 1]
        if a == b_:
            continue
        sl = slice(a, b_)
        ib, ip, ibs, ips = ix.b[sl], ix.p[sl], ix.bs[sl], ix.ps[sl]
        drift(vb, lb, ib, d, qb)
        drift(vsb, lsb, ibs, d, qb)
        drift(vp, lp, ip, d, qp)
        drift(vsp, lsp, ips, d, qp)
        pb = mb[ib] + msb[ibs]
        pp = mp[ip] + msp[ips]
        Ab[sl], Ap[sl] = pb, pp
        vB = vb[ib] + vsb[ibs]
        vP = vp[ip] + vsp[ips]
        y = ix.y[sl]
        if onesided:
            sB, IB = step(off[sl] + pb, y)
            sP, IP = step(off[sl] + pp, y)
            denB, denP = 1 + vB * IB, 1 + vP * IP
        else:
            s, I = step(off[sl] + pb + pp, y)
            sB, IB, sP, IP = s, I, s, I
            denB = denP = 1 + (vB + vP) * I
        Vtot[sl] = vB + vP
        for (m_, v_, idx, sc_, Ic, den) in ((mb, vb, ib, sB, IB, denB), (msb, vsb, ibs, sB, IB, denB),
                                           (mp, vp, ip, sP, IP, denP), (msp, vsp, ips, sP, IP, denP)):
            u, inv = np.unique(idx, return_inverse=True)
            ds = np.zeros((len(u), nch))
            di = np.zeros((len(u), nch))
            np.add.at(ds, inv, sc_ / den)
            np.add.at(di, inv, Ic / den)
            m_[u] += v_[u] * ds
            v_[u] = np.maximum(v_[u] - v_[u] ** 2 * di, 1e-6)
    return Ab, Ap, Vtot, {"mb": mb, "vb": vb, "mp": mp, "vp": vp}


def logloss_by_class(eta, y, mask, binary=False):
    """One-vs-rest binary log loss per class for rows in mask (used for per-class tuning) and multiclass log score."""
    P = probs(eta[mask], binary)
    yy = y[mask]
    out = []
    for c in range(1, C):
        p = np.clip(P[:, c], 1e-6, 1 - 1e-6)
        yc = yy == c
        out.append(-np.mean(np.where(yc, np.log(p), np.log1p(-p))))
    return np.array(out), float(-np.mean(np.log(np.clip(P[np.arange(len(yy)), yy], 1e-9, 1))))
