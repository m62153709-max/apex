"""Structural workload model (NFL-E23..E31).

Generative story for one team-game (all conditional on the pre-game information set):
  1. game script:  (z_a, z_c) ~ N(0, [[1,rho],[rho,1]]);  V_att ~ Poisson(mu_att exp(s_a z_a - s_a^2/2)),
     V_car likewise; team targets T ~ Binomial(V_att, tau).               (log-linear Poisson-lognormal volume model)
  2. availability: A_j ~ Bernoulli(p_play_j); role regime lim_j ~ Bernoulli(q_lim_j) (limited role if A_j=1).
  3. shares: multinomial logit over available players plus an "other" bucket, score s_j = x_j.beta + g*lim_j, so shares
     sum to one and a teammate's absence redistributes mass by the softmax (not by a fitted rule).
     counts n_j | T, pi ~ Dirichlet-multinomial(T; kappa*pi).
  4. receptions: Beta-binomial(n_j, p_j, kappa_c) with p_j = logistic(catch-rate shrinkage + QB effect + weather).
  5. yards: sum over events of iid draws from the league empirical per-event yardage pmf EXPONENTIALLY TILTED to the
     player's mean (heavy-tailed, skewed, discrete); mean varies across sims through a team-game frailty
     f_k = exp(sf z_k - sf^2/2) (5-point Gauss-Hermite) shared by the team => within-team correlation.
  6. QB: attempts = Binomial(V_att, share) (empirical starter share), completions Beta-binomial, yards tilted per completion.
The conditional-on-playing law of player i forces A_i=1 inside the softmax denominator (others stay random);
the unconditional law is the exact mixture (1-p_i) delta_0 + p_i * conditional.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from apex import SEED
from labs.football.phase2.players import PART, fit_part, predict_part, population
from labs.football.phase3.workload import data as D
from labs.football.phase3.workload.common import OUT, Q, SPEC, VAL, TEST, load_rows

S_SIM = 1200
YS = np.arange(-10, D.YMAX + 1)
GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(5)
GH_W = GH_W / GH_W.sum()
CAP = {"targets": 30, "rec": 25, "carries": 45, "pass_att": 70}
SHH = (1, 2, 4, 8, 16, 32)


def prep(R, tg):
    """Adds realised snap share, completions, QB-of-game state and flags."""
    L = pd.read_parquet(OUT / "log_states.parquet", columns=["pid", "game_id", "snap_pct", "comp"])
    R = R.merge(L.rename(columns={"snap_pct": "rsnap", "comp": "y_comp"}), on=["pid", "game_id"], how="left")
    R["lim"] = np.where(R.played == 1, (R.rsnap < 0.35).astype(float), np.nan)
    q = R[R.listed_qb == 1].drop_duplicates(["game_id", "team"])
    keep = ["game_id", "team", "was_qb", "d_comp_24_1.0", "d_att_24_1.0", "d_pass_yds_24_1.0"]
    q = q[keep].rename(columns={"was_qb": "qbsame", "d_comp_24_1.0": "qb_dc", "d_att_24_1.0": "qb_da", "d_pass_yds_24_1.0": "qb_dy"})
    R = R.merge(q, on=["game_id", "team"], how="left")
    R["qbchg"] = 1.0 - R.qbsame.fillna(1.0)
    for c, v in (("qb_dc", 0.0), ("qb_da", 0.0), ("qb_dy", 0.0)):
        R[c] = R[c].fillna(v)
    return R


def p_play_all(R):
    f = OUT / "p_play.parquet"
    if f.exists():
        return pd.read_parquet(f)
    pop = np.asarray(population(R, "snaps"))
    out = np.full(len(R), np.nan)
    for s in range(2016, 2027):
        b = fit_part(R[pop & (R.season < s).to_numpy() & (R.season >= 2013).to_numpy()])
        te = (R.season == s).to_numpy()
        out[te] = predict_part(b, R[te])["xgb_full"]
    r = pd.DataFrame({"event_id": R.event_id, "p_play": out})
    r.to_parquet(f)
    return r


def priors(R):
    d = R[(R.played == 1) & R.season.between(2013, 2017)]
    pr = {}
    for nm, (n, dn) in {"catch": ("y_rec", "y_targets"), "ypr": ("y_rec_yds", "y_rec"), "ypc": ("y_rush_yds", "y_carries")}.items():
        g = d.groupby("pos")[[n, dn]].sum()
        pr[nm] = {p: float(r.iloc[0] / max(r.iloc[1], 1)) for p, r in g.iterrows()}
    q = d[d.listed_qb == 1]
    pr["qcomp"] = float(q.y_comp.sum() / q.y_pass_att.sum())
    pr["qypc"] = float(q.y_pass_yds.sum() / q.y_comp.sum())
    return pr


def shr(R, num, den, rh, off, k, pri, bypos=True):
    p = R.pos.map(pri).fillna(np.mean(list(pri.values()))).to_numpy(float) if isinstance(pri, dict) else pri
    return (R[f"d_{num}_{rh}_{off}"].to_numpy(float) + k * p) / (R[f"d_{den}_{rh}_{off}"].to_numpy(float) + k)


def qb_rel(R, k=100.0, pri=0.64):
    return logit(np.clip((R.qb_dc.to_numpy() + k * pri) / (R.qb_da.to_numpy() + k), 0.3, 0.85)) - logit(pri)


def ctx(R):
    return np.column_stack([R.wind.to_numpy(float) / 10, R.dome.to_numpy(float), R.cold.to_numpy(float), R.margin.to_numpy(float) / 2])


# ---------------------------------------------------------------- components
def fit_volume(tg_tr, qbf):
    X = volx(tg_tr)
    sc = StandardScaler().fit(X)
    out = {"sc": sc}
    resid = {}
    for k, col in (("att", "T_att"), ("car", "T_car")):
        m = PoissonRegressor(alpha=1e-2, max_iter=500).fit(sc.transform(X), tg_tr[col])
        mu = m.predict(sc.transform(X))
        y = tg_tr[col].to_numpy(float)
        s2 = max(float(np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2)), 1e-4)
        out[k], out["s_" + k] = m, float(np.sqrt(s2))
        resid[k] = (y - mu) / np.sqrt(mu + s2 * mu ** 2)
    out["rho"] = float(np.corrcoef(resid["att"], resid["car"])[0, 1])
    out["tau"] = float(tg_tr.T_tgt.sum() / tg_tr.T_att.sum())
    return out


def volx(g):
    c = ["own_att_h2", "own_att_h4", "own_att_h8", "own_att_h16", "allow_att_h4", "allow_att_h16",
         "own_car_h2", "own_car_h4", "own_car_h8", "own_car_h16", "allow_car_h4", "allow_car_h16"]
    X = np.log(g[c].to_numpy(float))
    m = g.margin.to_numpy(float)
    return np.column_stack([X, m, m ** 2, g.home, g.dome, g.wind / 10, g.cold, (g.wind / 10) * (1 - g.dome),
                            g.team_pts, g.opp_pts, g.qbchg, g.qb_out])


def share_feats(R, kind):
    sh = "tgt_share" if kind == "tgt" else "car_share"
    cols = [np.log(R[f"{sh}_h{h}"].to_numpy(float) + 0.02) for h in SHH]
    cols += [np.log(R[f"snap_pct_h{h}"].to_numpy(float) + 0.05) for h in (2, 8)]
    cols += [(R.pos == "RB").to_numpy(float), (R.pos == "TE").to_numpy(float), (R.pos == "QB").to_numpy(float),
             np.minimum(R.depth.to_numpy(float), 3), R.lim.fillna(0).to_numpy(float) if "lim" in R else 0 * R.depth]
    return np.column_stack(cols)


def fit_share(Rg, kind, T):
    """Rg: candidate rows sorted by group, with columns grp (int), played. T: team total per row's group."""
    ycol = "y_targets" if kind == "tgt" else "y_carries"
    a = Rg[(Rg.played == 1) & ((Rg.pos != "QB") if kind == "tgt" else True)]
    a = a[a.groupby("grp").grp.transform("size") >= 2]
    X = share_feats(a, kind)
    g = a.grp.to_numpy()
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(g)]))
    n = a[ycol].to_numpy(float)
    Tg = T.reindex(g[starts]).to_numpy(float)
    ns = np.add.reduceat(n, starts)
    n0 = np.clip(Tg - ns, 0, None)
    Tt = ns + n0
    Z = a["vac_tgt" if kind == "tgt" else "vac_car"].to_numpy(float)[starts]
    p = X.shape[1]

    def f(w):
        b, t0, t1 = w[:p], w[p], w[p + 1]
        s = X @ b
        s0 = t0 + t1 * Z
        mx = np.maximum(np.maximum.reduceat(s, starts), s0)
        e = np.exp(s - mx[gid])
        e0 = np.exp(s0 - mx)
        den = np.add.reduceat(e, starts) + e0
        ll = np.sum(n * s) + np.sum(n0 * s0) - np.sum(Tt * (mx + np.log(den)))
        pi = e / den[gid]
        pi0 = e0 / den
        gb = X.T @ (n - Tt[gid] * pi)
        g0 = np.sum(n0 - Tt * pi0)
        g1 = np.sum(Z * (n0 - Tt * pi0))
        pen = 0.5 * 1.0 * np.sum(b ** 2)
        return -ll + pen, -np.r_[gb, g0, g1] + np.r_[1.0 * b, 0, 0]
    w0 = np.zeros(p + 2)
    w0[2] = 0.8
    w0[-2] = -1.0
    r = minimize(f, w0, jac=True, method="L-BFGS-B")
    b, t0, t1 = r.x[:p], r.x[p], r.x[p + 1]
    s = X @ b
    s0 = t0 + t1 * Z
    mx = np.maximum(np.maximum.reduceat(s, starts), s0)
    e = np.exp(s - mx[gid])
    den = np.add.reduceat(e, starts) + np.exp(s0 - mx)
    pi = e / den[gid]
    pb = Tt[gid] * pi * (1 - pi)
    rho = np.sum((n - Tt[gid] * pi) ** 2 - pb) / max(np.sum(pb * (Tt[gid] - 1)), 1e-9)
    kappa = float(np.clip(1 / max(rho, 1e-3) - 1, 3, 1000))
    return {"b": b, "t0": float(t0), "t1": float(t1), "kappa": kappa, "n_groups": len(starts), "nll": float(r.fun)}


def fit_catch(d, pri, hp, qrel):
    """d: played rows with targets>0. Logistic catch rate with shrinkage prior + QB effect + weather."""
    pt = shr(d, "rec", "tgt", hp["c_rh"], hp["c_off"], hp["c_k"], pri["catch"])
    X = np.column_stack([logit(np.clip(pt, 0.2, 0.95)), qrel, ctx(d), (d.pos == "RB").to_numpy(float), (d.pos == "TE").to_numpy(float)])
    n, y = d.y_targets.to_numpy(float), d.y_rec.to_numpy(float)
    m = LogisticRegression(C=10.0, max_iter=500).fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))],
                                                      sample_weight=np.r_[y, n - y] + 1e-9)
    p = m.predict_proba(X)[:, 1]
    mk = n > 1
    rho = np.sum((y - n * p)[mk] ** 2 - (n * p * (1 - p))[mk]) / np.sum((n * p * (1 - p) * (n - 1))[mk])
    return {"m": m, "kappa": float(np.clip(1 / max(rho, 1e-3) - 1, 3, 1000))}


def catch_pred(c, R, pri, hp, qrel):
    pt = shr(R, "rec", "tgt", hp["c_rh"], hp["c_off"], hp["c_k"], pri["catch"])
    X = np.column_stack([logit(np.clip(pt, 0.2, 0.95)), qrel, ctx(R), (R.pos == "RB").to_numpy(float), (R.pos == "TE").to_numpy(float)])
    return c["m"].predict_proba(X)[:, 1]


def fit_ratio(d, num, den, key, pri, k, extra=None, lo=1.0, hi=30.0):
    """Weighted ridge for yards per event: shrunk own history + weather/script (+QB) adjustment."""
    r = d[num].to_numpy(float) / d[den].to_numpy(float).clip(1)
    w = d[den].to_numpy(float)
    X = ratio_x(d, key, pri, k, extra)
    m = Ridge(alpha=5.0).fit(X, r, sample_weight=w)
    return {"m": m, "lo": lo, "hi": hi}


def ratio_x(d, key, pri, k, extra):
    nm, dn, pk = {"ypr": ("rec_yds", "rec", "ypr"), "ypc": ("rush_yds", "car", "ypc"), "qypc": ("pass_yds", "comp", None)}[key]
    pt = shr(d, nm, dn, 24, 1.0, k, pri[pk]) if pk else (d.qb_dy.to_numpy() + k * pri["qypc"]) / (d.qb_dc.to_numpy() + k)
    cols = [pt, ctx(d)]
    if extra is not None:
        cols.append(extra)
    cols.append(np.column_stack([(d.pos == "RB").to_numpy(float), (d.pos == "TE").to_numpy(float), (d.pos == "QB").to_numpy(float)]))
    return np.column_stack([c if c.ndim == 2 else c[:, None] for c in cols])


def ratio_pred(f, d, key, pri, k, extra=None):
    return np.clip(f["m"].predict(ratio_x(d, key, pri, k, extra)), f["lo"], f["hi"])


def fit_lim(a):
    cols = ["snap_pct_h2", "snap_pct_h8", "pct4", "pct_last", "frac4", "st_out", "st_doubt", "st_q", "pr_dnp", "pr_lim", "pr_full",
            "report", "depth", "depth_ok", "n_log", "margin", "vac_tgt", "vac_car", "is_RB", "is_WR", "is_TE"]
    m = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, min_child_weight=30, n_jobs=1, random_state=SEED)
    return cols, m.fit(a[cols].to_numpy(np.float32), a.lim.to_numpy(int))


# ---------------------------------------------------------------- event distributions
def base_pmfs(E, s):
    e = E[E.season < s]
    out = {}
    for kind in ("rec", "car"):
        for pos in ("RB", "WR", "TE", "QB", "ALL"):
            d = e[e.kind == kind] if pos == "ALL" else e[(e.kind == kind) & (e.pos == pos)]
            c = np.full(len(YS), 0.5)
            g = d.groupby("yds").n.sum()
            c[g.index.to_numpy() + 10] += g.to_numpy()
            out[(kind, pos)] = c / c.sum()
    return out


def tilt_cdf(p0, means):
    """cdf (M, Y) of p0(y) exp(theta y) with mean `means` (bisection on theta, stable log-sum-exp)."""
    lp = np.log(p0)[None, :]
    lo, hi = np.full(len(means), -0.35), np.full(len(means), 0.35)

    def mean(th):
        w = lp + th[:, None] * YS[None, :]
        w = np.exp(w - w.max(1, keepdims=True))
        return (w * YS).sum(1) / w.sum(1)
    mlo, mhi = mean(lo), mean(hi)
    tgt = np.clip(means, mlo + 1e-3, mhi - 1e-3)
    for _ in range(28):
        mid = (lo + hi) / 2
        up = mean(mid) < tgt
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    th = (lo + hi) / 2
    w = lp + th[:, None] * YS[None, :]
    w = np.exp(w - w.max(1, keepdims=True))
    return np.cumsum(w / w.sum(1, keepdims=True), axis=1)


def yard_sums(cnt, cdfs, kidx, rng):
    """cnt (S,) event counts; cdfs (5,Y); returns total yards per sim."""
    tot = np.zeros(len(cnt))
    C = int(cnt.sum())
    if C == 0:
        return tot
    rep = np.repeat(np.arange(len(cnt)), cnt)
    u = rng.random(C)
    kk = kidx[rep]
    v = np.empty(C)
    for k in range(5):
        m = kk == k
        if m.any():
            v[m] = YS[np.minimum(np.searchsorted(cdfs[k], u[m]), len(YS) - 1)]
    return np.bincount(rep, weights=v, minlength=len(cnt))


# ---------------------------------------------------------------- season fit and simulation
DEFAULT_HP = {"c_rh": 24, "c_off": 1.0, "c_k": 100.0, "ypr_k": 40.0, "ypc_k": 60.0, "qypc_k": 100.0, "sf": 0.15,
              "sim_lim": True, "sim_absence": True, "qb_effect": True, "script": True, "gamma_frailty": True}
LV39 = np.linspace(0.025, 0.975, 39)


def prep_all():
    R, tg = load_rows()
    R = prep(R, tg)
    R = R.merge(tg[["game_id", "team", "T_att", "T_car", "T_tgt"]], on=["game_id", "team"], how="left")
    R["grp"] = R.groupby(["game_id", "team"], sort=False).ngroup()
    pp = p_play_all(R)
    R = R.merge(pp, on="event_id", how="left")
    pops = {"pop_" + st: np.asarray(population(R, SPEC[st][3])) for st in SPEC}
    return pd.concat([R, pd.DataFrame(pops, index=R.index)], axis=1)


def fit_season(R, E, s, hp):
    tr = R[(R.season >= 2013) & (R.season < s)]
    pri = priors(R)
    G = tr.drop_duplicates("grp")
    G = G[G.T_att.notna()]
    par = {"pri": pri, "hp": hp}
    par["vol"] = fit_volume(G, None)
    T = R.groupby("grp")[["T_tgt", "T_car"]].first()
    par["tgt"] = fit_share(tr, "tgt", T.T_tgt)
    par["car"] = fit_share(tr, "car", T.T_car)
    d = tr[(tr.played == 1) & (tr.y_targets > 0) & (tr.pos != "QB")]
    qr = lambda x: qb_rel(x) if hp["qb_effect"] else np.zeros(len(x))
    par["catch"] = fit_catch(d, pri, hp, qr(d))
    ex = lambda x: qr(x)
    dr = tr[(tr.played == 1) & (tr.y_rec > 0) & (tr.pos != "QB")]
    par["ypr"] = fit_ratio(dr, "y_rec_yds", "y_rec", "ypr", pri, hp["ypr_k"], ex(dr), 3, 25)
    dc = tr[(tr.played == 1) & (tr.y_carries > 0)]
    par["ypc"] = fit_ratio(dc, "y_rush_yds", "y_carries", "ypc", pri, hp["ypc_k"], None, 0.5, 10)
    q = tr[(tr.listed_qb == 1) & (tr.played == 1) & (tr.y_pass_att > 0)]
    pt = shr(q, "comp", "att", 24, 1.0, 100.0, pri["qcomp"] if False else np.full(len(q), pri["qcomp"]))
    X = np.column_stack([logit(np.clip(pt, 0.4, 0.8)), ctx(q)])
    n, y = q.y_pass_att.to_numpy(float), q.y_comp.to_numpy(float)
    m = LogisticRegression(C=10.0, max_iter=500).fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[y, n - y] + 1e-9)
    p = m.predict_proba(X)[:, 1]
    rho = np.sum((y - n * p) ** 2 - n * p * (1 - p)) / np.sum(n * p * (1 - p) * (n - 1))
    par["qcomp"] = {"m": m, "kappa": float(np.clip(1 / max(rho, 1e-3) - 1, 3, 1000))}
    qc = q[q.y_comp > 0]
    par["qypc"] = fit_ratio(qc, "y_pass_yds", "y_comp", "qypc", pri, hp["qypc_k"], None, 4, 20)
    sh = (q.y_pass_att / q.T_att.clip(lower=1)).clip(0, 1).to_numpy()
    mg = np.abs(q.margin.to_numpy())
    edges = np.quantile(mg, [1 / 3, 2 / 3])
    par["qshare"] = {"edges": edges, "pool": [sh[np.digitize(mg, edges) == b] for b in range(3)]}
    a = tr[(tr.played == 1) & (tr.pos != "QB")]
    par["limc"], par["limm"] = fit_lim(a)
    par["base"] = base_pmfs(E, s)
    return par


def season_arrays(Rs, par):
    hp = par["hp"]
    pri = par["pri"]
    o = {}
    o["pplay"] = Rs.p_play.to_numpy(float)
    o["qlim"] = par["limm"].predict_proba(Rs[par["limc"]].to_numpy(np.float32))[:, 1] if hp["sim_lim"] else np.zeros(len(Rs))
    for kind in ("tgt", "car"):
        X = share_feats(Rs.assign(lim=0.0), kind)
        o["lin_" + kind] = X @ par[kind]["b"]
    o["pc"] = np.clip(catch_pred(par["catch"], Rs, pri, hp, qb_rel(Rs) if hp["qb_effect"] else np.zeros(len(Rs))), 0.2, 0.95)
    o["mu_ypr"] = ratio_pred(par["ypr"], Rs, "ypr", pri, hp["ypr_k"], qb_rel(Rs) if hp["qb_effect"] else np.zeros(len(Rs)))
    o["mu_ypc"] = ratio_pred(par["ypc"], Rs, "ypc", pri, hp["ypc_k"], None)
    pt = shr(Rs, "comp", "att", 24, 1.0, 100.0, np.full(len(Rs), pri["qcomp"]))
    Xq = np.column_stack([logit(np.clip(pt, 0.4, 0.8)), ctx(Rs)])
    o["pcq"] = np.clip(par["qcomp"]["m"].predict_proba(Xq)[:, 1], 0.4, 0.85)
    o["mu_qypc"] = ratio_pred(par["qypc"], Rs, "qypc", pri, hp["qypc_k"], None)
    return o


def vol_pred(G, par):
    X = par["vol"]["sc"].transform(volx(G))
    return par["vol"]["att"].predict(X), par["vol"]["car"].predict(X)


def qs(x, count):
    m = "inverted_cdf" if count else "linear"
    return np.quantile(x, Q, method=m), np.quantile(x, LV39, method=m)


def sim_group(g, o, par, mu_a, mu_c, rng):
    hp = par["hp"]
    K = len(g)
    V = par["vol"]
    S = S_SIM
    z = rng.standard_normal((S, 2))
    if hp["script"]:
        z2 = V["rho"] * z[:, 0] + np.sqrt(1 - V["rho"] ** 2) * z[:, 1]
        sa, sc = V["s_att"], V["s_car"]
    else:
        z2, sa, sc = z[:, 1], 0.0, 0.0
    Va = rng.poisson(mu_a * np.exp(sa * z[:, 0] - sa ** 2 / 2))
    Vc = rng.poisson(mu_c * np.exp(sc * z2 - sc ** 2 / 2))
    Tt = rng.binomial(Va, min(V["tau"], 1.0))
    sf = hp["sf"] if hp["gamma_frailty"] else 0.0
    fk = np.exp(sf * GH_Z - sf ** 2 / 2)
    kp, kr = rng.choice(5, size=S, p=GH_W), rng.choice(5, size=S, p=GH_W)
    A = rng.random((S, K)) < o["pplay"][None, :] if hp["sim_absence"] else np.ones((S, K), bool)
    lim = rng.random((S, K)) < o["qlim"][None, :]
    out = {}
    pos = g.pos.to_numpy(str)
    for kind, Tn in (("tgt", Tt), ("car", Vc)):
        P = par[kind]
        e = np.exp(o["lin_" + kind][None, :] + P["b"][-1] * lim) * ((pos != "QB") if kind == "tgt" else np.ones(K, bool))[None, :]
        vac = float(g["vac_tgt" if kind == "tgt" else "vac_car"].iloc[0])
        e0 = np.exp(P["t0"] + P["t1"] * vac)
        Dn = (A * e).sum(1) + e0
        stats = ("targets", "rec", "rec_yds") if kind == "tgt" else ("carries", "rush_yds")
        for i in range(K):
            if not g["pop_" + stats[0]].iloc[i]:
                continue
            pi = e[:, i] / (Dn - A[:, i] * e[:, i] + e[:, i])
            pb = np.clip(rng.beta(P["kappa"] * pi + 1e-6, P["kappa"] * (1 - pi) + 1e-6), 0, 1)
            n = rng.binomial(Tn, pb)
            res = {stats[0]: n}
            kidx = kp if kind == "tgt" else kr
            if kind == "tgt":
                pc = o["pc"][i]
                kc = par["catch"]["kappa"]
                rec = rng.binomial(n, np.clip(rng.beta(kc * pc, kc * (1 - pc)), 0, 1))
                res["rec"] = rec
                means = o["mu_ypr"][i] * fk
                cdfs = tilt_cdf(par["base"][("rec", pos[i] if pos[i] != "QB" else "WR")], means)
                res["rec_yds"] = yard_sums(rec, cdfs, kidx, rng)
            else:
                means = o["mu_ypc"][i] * fk
                cdfs = tilt_cdf(par["base"][("car", pos[i])], means)
                res["rush_yds"] = yard_sums(n, cdfs, kidx, rng)
            for st, x in res.items():
                out[(i, st)] = x
    for i in range(K):
        if g["pop_pass_att"].iloc[i]:
            sh = par["qshare"]
            b = int(np.digitize(abs(g.margin.iloc[i]), sh["edges"]))
            share = rng.choice(sh["pool"][b], size=S)
            att = rng.binomial(Va, share)
            pc = o["pcq"][i]
            kc = par["qcomp"]["kappa"]
            comp = rng.binomial(att, np.clip(rng.beta(kc * pc, kc * (1 - pc)), 0, 1))
            cdfs = tilt_cdf(par["base"][("rec", "ALL")], o["mu_qypc"][i] * fk)
            out[(i, "pass_att")] = att
            out[(i, "pass_yds")] = yard_sums(comp, cdfs, kp, rng)
    # joint (dependence) summaries: both variables above their own sim medians
    pairs = {}
    def pj(a, b, ia, ib, tag):
        m1, m2 = np.median(a), np.median(b)
        e1, e2 = a > m1, b > m2
        pairs[(ia, ib, tag)] = (float(m1), float(m2), float(np.mean(e1 & e2)), float(e1.mean()), float(e2.mean()))
    for i in range(K):
        if (i, "rec") in out:
            pj(out[(i, "rec")], out[(i, "rec_yds")], i, i, "rec_recyds")
        if (i, "carries") in out:
            pj(out[(i, "carries")], out[(i, "rush_yds")], i, i, "car_rushyds")
    qi = [i for i in range(K) if (i, "pass_yds") in out]
    ri = [i for i in range(K) if (i, "rec_yds") in out]
    if qi and ri:
        j = max(ri, key=lambda r: g["tgt_share_h4"].iloc[r])
        pj(out[(qi[0], "pass_yds")], out[(j, "rec_yds")], qi[0], j, "qb_rec")
    return out, pairs


def run_season(R, E, s, hp, par=None, groups_limit=None):
    par = par or fit_season(R, E, s, hp)
    Rs = R[R.season == s].reset_index(drop=True)
    o = season_arrays(Rs, par)
    G = Rs.drop_duplicates("grp").copy()
    mu_a, mu_c = vol_pred(G, par)
    mu = {g: (a, c) for g, a, c in zip(G.grp, mu_a, mu_c)}
    rng = np.random.default_rng(SEED + s)
    recs, pair_recs = [], []
    idx = Rs.groupby("grp").indices
    keys = list(idx)[:groups_limit]
    for gid in keys:
        ii = idx[gid]
        g = Rs.iloc[ii]
        og = {k: v[ii] for k, v in o.items()}
        res, prs = sim_group(g, og, par, *mu[gid], rng)
        for (ia, ib, tag), v in prs.items():
            pair_recs.append({"tag": tag, "ev1": g.event_id.iloc[ia], "ev2": g.event_id.iloc[ib], "m1": v[0], "m2": v[1],
                              "pj": v[2], "p1": v[3], "p2": v[4]})
        for (i, st), x in res.items():
            q9, q39 = qs(x, st in CAP)
            r = {"event_id": g.event_id.iloc[i], "stat": st, "q9": q9, "q39": q39, "mean": float(np.mean(x))}
            if st in CAP:
                h = np.bincount(np.minimum(x.astype(int), CAP[st]), minlength=CAP[st] + 1).astype(float)
                r["pmf"] = h / h.sum()
            recs.append(r)
    return pd.DataFrame(recs), par, pd.DataFrame(pair_recs)
