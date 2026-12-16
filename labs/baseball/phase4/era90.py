"""Phase IV: 1990-1999 game-log-only team-level run-distribution check (pre-registered section 3).
Train 1990-93, validation 1994-95 (shrinkage k, inning-scale constants), test 1996-99 (one look; `test` stage prints and saves).
  uv run python -m apex.resources run --name mlb_p4_era -- uv run python -m labs.baseball.phase4.era90 val|test
"""
import json
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson
import statsmodels.api as sm

from apex import PROCESSED, RAW, metrics as M

OUT = PROCESSED / "mlb_p4"
KT = 20          # per-team run cap in pmfs (0..19)
KI = 10          # per-half-inning run cap (0..9+)


def parse_ls(s):
    out, i = [], 0
    s = str(s)
    while i < len(s):
        ch = s[i]
        if ch == "(":
            j = s.index(")", i)
            out.append(int(s[i + 1:j]))
            i = j + 1
        elif ch == "x":
            out.append(-1)
            i += 1
        else:
            out.append(int(ch))
            i += 1
    return out


def load():
    fr = []
    for y in range(1990, 2000):
        z = zipfile.ZipFile(RAW / "mlb" / "holdout_gl_pre2000" / f"gl{y}.zip")
        d = pd.read_csv(z.open(f"gl{y}.txt"), header=None, low_memory=False)
        d = d[[0, 1, 3, 6, 9, 10, 11, 13, 14, 16, 19, 20]].copy()
        d.columns = ["date", "num", "vis", "home", "vruns", "hruns", "outs", "comp", "forf", "park", "vls", "hls"]
        d["season"] = y
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d = d[d.comp.isna() & d.forf.isna() & (d.outs >= 51) & (d.vruns != d.hruns)].copy()
    d["date"] = pd.to_datetime(d.date.astype(str), format="%Y%m%d")
    d = d.sort_values(["date", "num", "home"]).reset_index(drop=True)
    d["vl"] = d.vls.map(parse_ls)
    d["hl"] = d.hls.map(parse_ls)
    ok = (d.vl.map(sum) == d.vruns) & (d.hl.map(lambda x: sum(v for v in x if v > 0)) == d.hruns)
    d = d[ok].reset_index(drop=True)
    d["extra"] = (d.vl.map(len) > 9).astype(int)
    d["gid"] = d.home + d.date.dt.strftime("%Y%m%d") + d.num.astype(str)
    return d


def features(d, k, kp=160):
    """As-of (strictly earlier games) shrunk offence/defence rates and park factor; prior = previous season, then league."""
    rows, cur, prior, season = [], {}, {}, None
    parkc, parkp, lgc, lgp = {}, {}, [0.0, 0], 4.5
    for r in d.itertuples():
        if r.season != season:
            prior = {t: (v[0] / max(v[2], 1), v[1] / max(v[2], 1)) for t, v in cur.items()}
            parkp = {p: (v[0], v[1]) for p, v in parkc.items()}
            lgp = lgc[0] / max(lgc[1], 1) if lgc[1] else 4.5
            cur, parkc, lgc, season = {}, {}, [0.0, 0], r.season
        lg = (lgc[0] + 200 * lgp) / (lgc[1] + 200)       # league runs per team-game
        f = [lg]
        for t, o in ((r.home, r.vis), (r.vis, r.home)):
            c = cur.get(t, [0, 0, 0])
            p = prior.get(t, (lgp, lgp))
            f += [(c[0] + k * (0.5 * p[0] + 0.5 * lgp)) / (c[2] + k) / lg]     # runs scored per game relative to league
        for t in (r.home, r.vis):                                   # allowed (for the opponent's offence)
            c = cur.get(t, [0, 0, 0])
            p = prior.get(t, (lgp, lgp))
            f += [(c[1] + k * (0.5 * p[1] + 0.5 * lgp)) / (c[2] + k) / lg]
        pk = parkc.get(r.park, [0.0, 0]); pp = parkp.get(r.park, (0.0, 0))
        n = pk[1] + pp[1]
        f.append(((pk[0] + pp[0]) / max(n, 1) / (2 * lg) * n + kp) / (n + kp) if n else 1.0)
        rows.append(f)
        for t, rs, ra in ((r.home, r.hruns, r.vruns), (r.vis, r.vruns, r.hruns)):
            c = cur.setdefault(t, [0, 0, 0]); c[0] += rs; c[1] += ra; c[2] += 1
        lgc[0] += r.hruns + r.vruns; lgc[1] += 2
        pk = parkc.setdefault(r.park, [0.0, 0]); pk[0] += r.hruns + r.vruns; pk[1] += 1
    return pd.DataFrame(rows, columns=["lg", "h_off", "a_off", "h_def", "a_def", "pf"])


def long(d, F):
    fr = []
    for side, opp, home in (("h", "a", 1), ("a", "h", 0)):
        fr.append(pd.DataFrame({"gi": np.arange(len(d)), "side": side, "y": d.hruns if home else d.vruns, "season": d.season,
                                "lg": np.log(F.lg), "off": np.log(F[f"{side}_off"]), "def": np.log(F[f"{opp}_def"]),
                                "park": np.log(F.pf), "home": home}))
    return pd.concat(fr, ignore_index=True)


def fit_mu(L, tr):
    X = sm.add_constant(L[["off", "def", "park", "home"]].astype(float), has_constant="add")
    m = sm.GLM(L.y[tr], X[tr], family=sm.families.Poisson(), offset=L.lg[tr]).fit()
    return np.exp(X.to_numpy() @ m.params.to_numpy() + L.lg.to_numpy()), m


def fit_r(y, mu):
    r = minimize_scalar(lambda lr: -nbinom.logpmf(y, np.exp(lr), np.exp(lr) / (np.exp(lr) + mu)).sum(), bounds=(-2, 6), method="bounded")
    return float(np.exp(r.x))


def nb_pmf(mu, r):
    p = nbinom.pmf(np.arange(KT)[None, :], r, (r / (r + mu))[:, None])
    p[:, -1] += np.maximum(1 - p.sum(1), 0)
    return p / p.sum(1, keepdims=True)


# --------------------------------------------------------------------------------------------- inning-level model
class Inning:
    """Shape from 1990-93 line scores: pooled half-inning pmf q, inning multipliers w_i, extras multiplier, exponential tilt."""
    def __init__(self, d):
        cnt = np.zeros(KI)
        tot, n = np.zeros(9), np.zeros(9)
        ex, nex = 0.0, 0
        for vl, hl in zip(d.vl, d.hl):
            for ls in (vl, hl):
                for i, v in enumerate(ls):
                    if v < 0:
                        continue
                    cnt[min(v, KI - 1)] += 1
                    if i < 9:
                        tot[i] += v; n[i] += 1
                    else:
                        ex += v; nex += 1
        self.q = cnt / cnt.sum()
        m = tot / n
        self.w = m / m.mean()                  # inning multipliers (mean 1 over innings 1-9)
        self.wx = (ex / max(nex, 1)) / (tot.sum() / n.sum())
        self.grid = np.linspace(-3, 3, 241)
        self.cdf = np.array([self._cdf(l) for l in self.grid])
        self.mean = np.array([(np.exp(l * np.arange(KI)) * self.q * np.arange(KI)).sum() / (np.exp(l * np.arange(KI)) * self.q).sum() for l in self.grid])

    def _cdf(self, l):
        p = np.exp(l * np.arange(KI)) * self.q
        return np.cumsum(p / p.sum())

    def cdf_for_mean(self, m):
        """tilted cdf table for target means m (any shape) by interpolation of the tilt grid."""
        m = np.clip(m, self.mean[0] + 1e-6, self.mean[-1] - 1e-6)
        i = np.clip(np.searchsorted(self.mean, m), 1, len(self.mean) - 1)
        wt = ((m - self.mean[i - 1]) / (self.mean[i] - self.mean[i - 1]))[..., None]
        return (1 - wt) * self.cdf[i - 1] + wt * self.cdf[i]


def draw(cdf, rng):
    """cdf (..., KI) -> int draw."""
    u = rng.random(cdf.shape[:-1])
    return (u[..., None] > cdf).sum(-1)


def simulate_games(inn, mu, N, rng, c0, chunk=400):
    """mu (G,2) = [away, home] expected team runs -> joint (G,KT,KT) counts [away,home] and P(extra)."""
    G = len(mu)
    joint = np.zeros((G, KT, KT))
    extra = np.zeros(G)
    for s in range(0, G, chunk):
        e = min(G, s + chunk)
        m_in = mu[s:e, None, :] * c0[None, None, :] / 9.0 * inn.w[None, :, None]    # (g,9,2)
        cdf = inn.cdf_for_mean(m_in)                                                 # (g,9,2,KI)
        g = e - s
        u = rng.random((g, N, 9, 2))
        r = (u[..., None] > cdf[:, None]).sum(-1)                                    # (g,N,9,2)
        away = r[..., 0].sum(2)
        h8 = r[:, :, :8, 1].sum(2)
        x9 = r[:, :, 8, 1]
        home = np.where(h8 > away, h8, h8 + x9)
        # walk-off cap in the bottom of the 9th
        wo = (h8 <= away) & (h8 + x9 > away)
        home = np.where(wo, away + 1, home)
        tie = (h8 <= away) & (h8 + x9 == away)
        extra_f = tie.copy()
        if tie.any():
            ti = np.argwhere(tie)
            gi, si = ti[:, 0], ti[:, 1]
            a, h = away[gi, si].copy(), home[gi, si].copy()
            live = np.ones(len(gi), bool)
            mx = mu[s:e][gi] * c0[None, :] / 9.0 * inn.wx
            cx = inn.cdf_for_mean(mx)                                                 # (n,2,KI)
            for _ in range(20):
                li = np.flatnonzero(live)
                if li.size == 0:
                    break
                ra = (rng.random(li.size)[:, None] > cx[li, 0]).sum(1)
                rh = (rng.random(li.size)[:, None] > cx[li, 1]).sum(1)
                an, hn = a[li] + ra, h[li] + rh
                hn = np.where(hn > an, an + 1, hn)          # walk-off: home ends one run ahead
                a[li], h[li] = an, hn
                live[li] = an == hn
            home[gi, si] = h
            away[gi, si] = a
        aa, hh_ = np.minimum(away, KT - 1), np.minimum(home, KT - 1)
        idx = (np.arange(g)[:, None] * KT * KT + aa * KT + hh_).ravel()
        joint[s:e] = np.bincount(idx, minlength=g * KT * KT).reshape(g, KT, KT)
        extra[s:e] = extra_f.mean(1)
    return joint / N, extra


def crps_pmf(pmf, y):
    cdf = np.cumsum(pmf, 1)
    return ((cdf - (np.arange(pmf.shape[1])[None, :] >= y[:, None])) ** 2).sum(1)


def totals_margin(jt):
    G = jt.shape[0]
    tot = np.zeros((G, 2 * KT - 1))
    mar = np.zeros((G, 2 * KT - 1))
    for a in range(KT):
        tot[:, a:a + KT] += jt[:, a, :]
        mar[:, KT - 1 - a:2 * KT - 1 - a] += jt[:, a, :]
    return tot, mar


def indep_joint(pa, ph):
    return pa[:, :, None] * ph[:, None, :]


def main():
    stage = sys.argv[1]
    d = load()
    print("games", len(d), d.groupby("season").size().to_dict(), flush=True)
    tr_s, va_s, te_s = (1990, 1993), (1994, 1995), (1996, 1999)
    best = None
    tried = 0
    for k in (10, 25, 50, 100):
        F = features(d, k)
        L = long(d, F)
        tr = ((L.season >= tr_s[0]) & (L.season <= tr_s[1])).to_numpy()
        va = ((L.season >= va_s[0]) & (L.season <= va_s[1])).to_numpy()
        mu, m = fit_mu(L, tr)
        dev = -poisson.logpmf(L.y[va], mu[va]).mean()
        tried += 1
        if best is None or dev < best[0]:
            best = (dev, k, F, L, mu, m, tr, va)
    _, k, F, L, mu, m, tr, va = best
    te = ((L.season >= te_s[0]) & (L.season <= te_s[1])).to_numpy()
    r = fit_r(L.y.to_numpy()[tr], mu[tr])
    print("k", k, "r", round(r, 2), "coef", m.params.round(3).to_dict(), flush=True)
    G = len(d)
    Lh = L[L.side == "h"].reset_index(drop=True)
    La = L[L.side == "a"].reset_index(drop=True)
    muh, mua = mu[(L.side == "h").to_numpy()], mu[(L.side == "a").to_numpy()]
    inn = Inning(d[(d.season >= tr_s[0]) & (d.season <= tr_s[1])])
    rng = np.random.default_rng(90)
    # scale constants c0 (away, home) on validation so that simulated mean runs equal the observed mean (validation only)
    vi = np.flatnonzero(((d.season >= va_s[0]) & (d.season <= va_s[1])).to_numpy())[:1200]
    c0 = np.array([1.0, 1.0])
    for it in range(4):
        jt, _ = simulate_games(inn, np.column_stack([mua[vi], muh[vi]]), 300, np.random.default_rng(5 + it), c0)
        sa = (jt.sum(2) * np.arange(KT)).sum(1).mean()
        sh = (jt.sum(1) * np.arange(KT)).sum(1).mean()
        c0 = c0 * np.array([d.vruns.to_numpy()[vi].mean() / sa, d.hruns.to_numpy()[vi].mean() / sh])
        print("c0", it, c0.round(4), flush=True)
    sel = np.flatnonzero((d.season >= (va_s[0] if stage == "val" else te_s[0])).to_numpy() &
                         (d.season <= (va_s[1] if stage == "val" else te_s[1])).to_numpy())
    N = 1500
    jt_sim, ex_sim = simulate_games(inn, np.column_stack([mua[sel], muh[sel]]), N, rng, c0)
    pa_nb, ph_nb = nb_pmf(mua[sel], r), nb_pmf(muh[sel], r)
    jt_nb = indep_joint(pa_nb, ph_nb)
    ya, yh = np.minimum(d.vruns.to_numpy()[sel], KT - 1), np.minimum(d.hruns.to_numpy()[sel], KT - 1)
    res = {"stage": stage, "n_games": int(len(sel)), "k": k, "r": r, "c0": c0.tolist(), "n_variants_tried": tried + 4 * 4}
    ma_s, mh_s = jt_sim.sum(2), jt_sim.sum(1)
    cr = lambda pm, y: crps_pmf(pm, y)
    res["team_crps"] = {"sim": float((cr(ma_s, ya) + cr(mh_s, yh)).mean() / 2), "nb": float((cr(pa_nb, ya) + cr(ph_nb, yh)).mean() / 2)}
    ls = lambda pm, y: -np.log(np.clip(pm[np.arange(len(y)), y], 1e-9, 1))
    ps = np.clip(ma_s, 1e-4, 1); ph_ = np.clip(mh_s, 1e-4, 1)
    res["team_logscore"] = {"sim": float((ls(ps / ps.sum(1, keepdims=True), ya) + ls(ph_ / ph_.sum(1, keepdims=True), yh)).mean() / 2),
                            "nb": float((ls(pa_nb, ya) + ls(ph_nb, yh)).mean() / 2)}
    ts, ms_ = totals_margin(jt_sim)
    tn, mn = totals_margin(jt_nb)
    yt, ym = ya + yh, yh - ya + KT - 1
    res["total_crps"] = {"sim": float(cr(ts, yt).mean()), "nb": float(cr(tn, yt).mean())}
    res["margin_crps"] = {"sim": float(cr(ms_, ym).mean()), "nb": float(cr(mn, ym).mean())}
    # extra innings: tie after regulation proxy for nb = P(equal scores)
    tie_nb = (pa_nb * ph_nb).sum(1)
    yex = d.extra.to_numpy()[sel].astype(float)
    res["extra"] = {"base_rate": float(yex.mean()), "sim_mean": float(ex_sim.mean()), "nb_tie_mean": float(tie_nb.mean())}
    out = {"res": res, "arrays": None}
    np.savez(OUT / f"era90_{stage}.npz", sel=sel, ex_sim=ex_sim, tie_nb=tie_nb, yex=yex, ya=ya, yh=yh,
             crps_sim=cr(ma_s, ya) + cr(mh_s, yh), crps_nb=cr(pa_nb, ya) + cr(ph_nb, yh), tcrps_sim=cr(ts, yt), tcrps_nb=cr(tn, yt),
             mcrps_sim=cr(ms_, ym), mcrps_nb=cr(mn, ym), date=d.date.dt.strftime("%Y-%m-%d").to_numpy()[sel],
             pt_sim=ts.mean(0), pt_nb=tn.mean(0), shut_sim=np.array([jt_sim[:, 0, :].sum(), jt_sim[:, :, 0].sum()]) / len(sel),
             shut_nb=np.array([pa_nb[:, 0].sum(), ph_nb[:, 0].sum()]) / len(sel),
             shut_obs=np.array([(ya == 0).mean(), (yh == 0).mean()]))
    json.dump(res, open(OUT / f"era90_{stage}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
