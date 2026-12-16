"""Phase IV per-minute rate engine for player stats, conditional on actual minutes (as Phase III 'cond').
Rate = exponentially-weighted (per appearance decay d) sums with shrinkage k to a position prior, history optionally
opponent-adjusted; times a multiplicative Poisson-regression context factor; NB predictive with moment dispersion by group.
Everything is estimated on seasons 2017..s-1 and scored on season s (played rows, one row per player-game)."""
import numpy as np, pandas as pd
from scipy.signal import lfilter
from labs.basketball.phase2 import models as M
from labs.basketball.phase3.perf import core as PC, evalu as V
from labs.basketball.phase4.player import common as C

STATS = ["pts", "reb", "ast", "fg3a", "fg3m"]
DEC_OLD = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995]
DEC_NEW = [0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995]
KGRID = M.KGRID


def load():
    f = PC.load()
    f = f.sort_values(["athlete_id", "tip", "game_id"], kind="stable").reset_index(drop=True)
    return f


def pos_allowance(f, kappa, decay=0.97, league_decay=0.9995, role_split=True):
    """Pre-game opponent allowance ratio by defending team x (position[, role]) cell for each stat, shrunk to 1 with
    prior weight kappa minutes. Returns {stat: array(len(f))}. Cell totals are those of the OPPOSING players in the game."""
    ncell = 6 if role_split else 3
    role = (f.em2.to_numpy(float) >= 22).astype(int)
    cell = (f.pos.to_numpy(int) * 2 + role) if role_split else f.pos.to_numpy(int)
    pl = f.played.to_numpy() == 1
    g = pd.DataFrame({"game_id": f.game_id.to_numpy(), "def": f.opp_id.to_numpy(), "cell": cell, "tip": f.tip.to_numpy(),
                      "season": f.season.to_numpy(), "min": f["min"].to_numpy(float)})
    for s in STATS:
        g[s] = f[s].to_numpy(float)
    gp = g[pl]
    agg = gp.groupby(["game_id", "def", "cell"]).agg({**{s: "sum" for s in STATS}, "min": "sum", "tip": "first", "season": "first"}).reset_index()
    games = agg.groupby("game_id").tip.first().sort_values(kind="stable")
    blocks = games.groupby(games).groups                       # tip -> game ids (strictly-past updates by tip block)
    byg = {k: d for k, d in agg.groupby("game_id")}
    Y = {}; Bm = {}; League_y = np.zeros((len(STATS), ncell)); League_m = np.zeros(ncell) + 1e-6
    ratio_store = {}
    season_seen = {}
    for tip, gids in blocks.items():
        pre = {}
        Lrate = League_y / League_m[None, :]
        for gid in gids:
            d = byg[gid]
            for t in d["def"].unique():
                a = Y.get(t); b = Bm.get(t)
                if a is None:
                    a = np.zeros((len(STATS), ncell)); b = np.zeros(ncell)
                r = ((a + kappa * Lrate) / (b[None, :] + kappa)) / np.clip(Lrate, 1e-6, None)
                pre[(gid, t)] = r
        ratio_store.update(pre)
        for gid in gids:
            d = byg[gid]
            for t, dd in d.groupby("def"):
                a = Y.get(t); b = Bm.get(t)
                if a is None:
                    a = np.zeros((len(STATS), ncell)); b = np.zeros(ncell)
                sea = dd.season.iloc[0]
                if season_seen.get(t) != sea:
                    a = a * 0.5; b = b * 0.5; season_seen[t] = sea
                a = a * decay; b = b * decay
                c = dd.cell.to_numpy(int)
                for j, s in enumerate(STATS):
                    np.add.at(a[j], c, dd[s].to_numpy())
                np.add.at(b, c, dd["min"].to_numpy())
                Y[t], Bm[t] = a, b
            League_y *= league_decay; League_m *= league_decay
            for j, s in enumerate(STATS):
                np.add.at(League_y[j], d.cell.to_numpy(int), d[s].to_numpy())
            np.add.at(League_m, d.cell.to_numpy(int), d["min"].to_numpy())
    out = {s: np.ones(len(f)) for s in STATS}
    keys = list(zip(f.game_id.to_numpy(), f.opp_id.to_numpy()))
    for i, k in enumerate(keys):
        r = ratio_store.get(k)
        if r is not None:
            for j, s in enumerate(STATS):
                out[s][i] = r[j, cell[i]]
    return {s: np.clip(v, 0.6, 1.6) for s, v in out.items()}


def ew_pre(f, vals, decays):
    """Pre-game exponentially weighted sums per player over played rows (decay per appearance).
    vals: (n, m) series; returns (n, m, ndec) sums known before each row. f sorted by athlete, tip."""
    n, m = vals.shape
    out = np.zeros((n, m, len(decays)), np.float32)
    pid = f.athlete_id.to_numpy(); pl = f.played.to_numpy() == 1
    bounds = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1, n]
    for a, b in zip(bounds[:-1], bounds[1:]):
        p = pl[a:b]
        if not p.any():
            continue
        x = vals[a:b][p]                                   # (np, m)
        post = np.stack([lfilter([1.0], [1.0, -d], x, axis=0) for d in decays], axis=2)   # (np, m, nd)
        k = np.cumsum(p) - p                              # number of played rows strictly before each row
        has = k > 0
        idx = np.clip(k - 1, 0, None)
        o = post[idx]
        o[~has] = 0
        out[a:b] = o
    return out


def tune_rate(sy, sm, y, m, pr, mask, kgrid=KGRID, phi=0.05):
    """(d index, k) maximising NB loglik on training rows. sy,sm: (n, nd)."""
    best = None
    for di in range(sy.shape[1]):
        for k in kgrid:
            r = (sy[:, di] + k * pr) / (sm[:, di] + k)
            ll = PC.nb_ll(y[mask], np.clip(m * r, 1e-6, None)[mask], phi).mean()
            if best is None or ll > best[0]:
                best = (ll, di, k)
    return best[1], best[2]


def context_design(f, stat, ctx, rpos=None):
    st = {"fta": "pts", "pts3": "pts"}.get(stat, stat)
    cols = [f.home.to_numpy(float), (f.rest.to_numpy(float) == 0).astype(float), f.playoff.to_numpy(float),
            np.log(f.opp_pace.to_numpy(float) / 98.0), (f.exp_pts.to_numpy(float) - 110) / 20,
            np.abs(f.exp_margin.to_numpy(float)) / 10, np.log(np.clip(f.usage_r.to_numpy(float), 0.5, 3))]
    if ctx == "team":
        cols.append(np.log(np.clip(f[f"allow_{st}"].to_numpy(float), 0.3, 3)))
    elif ctx == "pos":
        cols.append(np.log(rpos[st]))
    elif ctx == "team+pos":
        cols += [np.log(np.clip(f[f"allow_{st}"].to_numpy(float), 0.3, 3)), np.log(rpos[st])]
    return np.column_stack(cols)


def fit_variant(f, stat, tr, ev, hist, ctx, decays, series, rpos_ctx=None, adj=None):
    """hist: key into `series` dict giving (sy (n,nd)) ; series['min'] (n,nd). Returns eval-row rate (per minute incl. context), phi."""
    y = f[stat].to_numpy(float); m = f["min"].to_numpy(float)
    played = f.played.to_numpy() == 1
    mtr = tr & played
    prior = M.position_prior(f[mtr]) if False else None
    pr_tab = np.array([f[stat][mtr & (f.pos == k)].sum() / max(f["min"][mtr & (f.pos == k)].sum(), 1) for k in (0, 1, 2)])
    pr = pr_tab[f.pos.to_numpy(int)]
    sy, sm = series[hist], series["min"]
    di, k = tune_rate(sy, sm, y, m, pr, mtr)
    base = (sy[:, di] + k * pr) / (sm[:, di] + k)
    X = context_design(f, stat, ctx, rpos_ctx)
    mod = PC.fit_beta(X, y, m * base, mtr)
    fac = np.clip(mod.predict(X), 0.2, 5)
    mu = m * base * fac
    phi = PC.moment_phi(y, mu, f.grp.to_numpy(int), mtr)[f.grp.to_numpy(int)]
    return base * fac, phi, (decays[di], k)


def score_rows(f, stat, ev, rate, phi):
    """Conditional-on-minutes NB CRPS/log score on played evaluation rows (one row per player-game)."""
    sel = ev & (f.played.to_numpy() == 1)
    y = f[stat].to_numpy(float)[sel]; m = f["min"].to_numpy(float)[sel]
    pm = V.nb_pmf(rate[sel] * m, phi[sel], M.KMAX[stat])
    sc = V.score(y, pm)
    return np.flatnonzero(sel), sc["crps"], sc["logs"]
