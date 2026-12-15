"""Roster-aware team strength: sum of expected minutes x player impact, from pre-game information only."""
import numpy as np
import pandas as pd

BOX = ["pts", "reb", "ast", "fg3m", "use"]
LONG = 4          # decay index 0.99


def game_score_rate(p, g):
    """Each player's game-score per minute before each of his games (decayed, shrunk to replacement)."""
    x = p[p.minutes > 0].merge(g[["game_id", "tip"]], on="game_id").sort_values(["athlete_id", "tip"])
    gs = (x.pts + 0.4 * x.field_goals_made - 0.7 * x.field_goals_attempted
          - 0.4 * (x.free_throws_attempted - x.free_throws_made) + 0.7 * x.offensive_rebounds
          + 0.3 * x.defensive_rebounds + x.steals + 0.7 * x.ast + 0.7 * x.blocks - 0.4 * x.fouls - x.turnovers)
    return x.assign(gs=gs)


def wowy_values(p, g, lam=60.0, half_life_days=365.0, prior_scale=18.0):
    """With-or-without-you impact: ridge of game margin on player minute shares (home minus away), shrunk to a
    box-score prior, refit on the 1st of each month using only earlier games. Returns {month: {athlete: value}}."""
    x = game_score_rate(p, g)
    gm = g[g.completed].set_index("game_id")
    x = x[x.game_id.isin(gm.index)].copy()
    x["sign"] = np.where(x.team_id.to_numpy() == gm.home_id.reindex(x.game_id).to_numpy(), 1.0, -1.0)
    x["share"] = x.sign * x.minutes / 48.0
    margin = (gm.home_score - gm.away_score).astype(float)
    day = ((gm.tip - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds() / 86400)
    home = (~gm.neutral).astype(float)
    ids = {a: i for i, a in enumerate(np.sort(x.athlete_id.unique()))}
    x["col"] = x.athlete_id.map(ids)
    order = gm.sort_values("tip").index.to_numpy()
    row = pd.Series(np.arange(len(order)), index=order)
    x["row"] = row.reindex(x.game_id).to_numpy()
    from scipy.sparse import csr_matrix, hstack
    X = csr_matrix((x.share, (x.row, x.col)), shape=(len(order), len(ids)))
    H = csr_matrix(home.reindex(order).to_numpy()[:, None])
    Z = hstack([X, H]).tocsr()
    y, d = margin.reindex(order).to_numpy(), day.reindex(order).to_numpy()
    months = sorted(set(pd.date_range("2018-10-01", "2027-01-01", freq="MS").strftime("%Y-%m")))
    cum = x.sort_values("row")
    out = {}
    for m in months:
        start = (pd.Timestamp(m + "-01", tz="UTC") - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds() / 86400
        n = int(np.searchsorted(d, start - 0.5))
        lo = int(np.searchsorted(d, start - 3 * 365))
        if n - lo < 500:
            continue
        w = 0.5 ** ((start - d[lo:n]) / half_life_days)
        sub = cum[(cum.row >= lo) & (cum.row < n)]
        ww = 0.5 ** ((start - d[sub.row.to_numpy()]) / half_life_days) * sub.minutes.to_numpy()
        num = np.bincount(sub.col, weights=ww * sub.gs.to_numpy() / sub.minutes.to_numpy(), minlength=len(ids))
        den = np.bincount(sub.col, weights=ww, minlength=len(ids))
        rate = (num + 0.2 * 200) / (den + 200)          # replacement level 0.20 per minute
        prior = np.append(prior_scale * (rate - 0.2) * 1.0, 2.5)
        A = Z[lo:n]
        Aw = A.multiply(w[:, None]).tocsr()
        lhs = (Aw.T @ A).toarray()
        pen = np.full(len(ids) + 1, lam)
        pen[-1] = 1.0
        lhs[np.diag_indices_from(lhs)] += pen
        beta = np.linalg.solve(lhs, Aw.T @ y[lo:n] + pen * prior)
        out[m] = {a: (float(beta[i]), float(rate[i] - 0.2)) for a, i in ids.items() if den[i] > 0}
    return out


def team_features(frame, rows, values, par):
    """Per (game_id, team_id): expected-minutes-weighted strength tonight and relative to the recent rotation."""
    f = frame.merge(rows[["game_id", "team_id", "athlete_id", "p_play", "mhat"]], on=["game_id", "team_id", "athlete_id"], how="inner")
    key = ["game_id", "team_id"]
    tonight = (f.p_play * f.mhat).astype(float)
    recent = (f.share10 * f.em1).astype(float)
    for name, w in (("tn", tonight), ("rc", recent)):
        f["w_" + name] = 240.0 * w / w.groupby([f.game_id, f.team_id]).transform("sum").clip(lower=1)
    pr = {s: np.asarray(par["prior"].get(s, [0.45] * 3)) for s in BOX}
    pr["use"] = np.array([0.45, 0.45, 0.45])
    month = f.tip.dt.strftime("%Y-%m").to_numpy()
    ath = f.athlete_id.to_numpy()
    val = np.array([values.get(m, {}).get(a, (0.0, 0.0)) for m, a in zip(month, ath)])
    f["v_wowy"], f["v_gs"] = val[:, 0], val[:, 1]
    cols = {}
    for s in BOX:
        rate = (f[f"S{LONG}_{s}"] + 100 * pr[s][f.pos.to_numpy(int)]) / (f[f"S{LONG}_min"] + 100)
        cols[s] = rate
    cols["gs"], cols["wowy"] = f.v_gs, f.v_wowy / 48.0
    agg = {}
    for c, r in cols.items():
        agg[f"{c}_lvl"] = f.w_tn * r
        agg[f"{c}_dlt"] = (f.w_tn - f.w_rc) * r
    a = pd.DataFrame(agg)
    a["short_min"] = tonight
    a[key] = f[key]
    return a.groupby(key).sum().reset_index()


ROSTER_BOX = [f"{c}_{k}" for c in BOX + ["gs"] for k in ("lvl", "dlt")] + ["short_min"]
ROSTER_WOWY = ["wowy_lvl", "wowy_dlt", "short_min"]


def attach(g, tf, cols):
    """Home-minus-away differences on a game frame."""
    h = g[["game_id", "home_id"]].merge(tf, left_on=["game_id", "home_id"], right_on=["game_id", "team_id"], how="left")
    a = g[["game_id", "away_id"]].merge(tf, left_on=["game_id", "away_id"], right_on=["game_id", "team_id"], how="left")
    for c in cols:
        g[c] = np.nan_to_num(h[c].to_numpy(float) - a[c].to_numpy(float))
    return g
