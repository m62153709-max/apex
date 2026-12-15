"""Starting-pitcher workload: pmf of batters faced, from earlier appearances only.

Two means, one distribution method (training residuals by predicted-mean bin):
  ewma: tuned blend of an exponentially weighted start BF and all-appearance BF, shrunk to the trailing league mean
  ml:   boosted regression on workload, rest, bullpen, team-hook and opponent features
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from apex import SEED
from labs.baseball.phase2 import data as D

MAXBF = 45
BINS = np.array([0, 9, 14, 17, 19, 21, 22, 23, 24, 26, 99])
HL = (2, 4, 8, 16)
N0 = (0.5, 1.0, 3.0)


def team_rates(pa):
    """Trailing (half-life 365 d) batting K share and reach share per batting team, before each day."""
    V = np.column_stack([(pa.cls == 1), (pa.cls >= 2), np.ones(len(pa))]).astype(float)

    def at(teams, days):
        a = D.asof(pa.batteam.to_numpy(object), pa.day.to_numpy(), V, teams, days, 365.0)
        return (a[:, 0] + 500 * 0.215) / (a[:, 2] + 500), (a[:, 1] + 500 * 0.31) / (a[:, 2] + 500)

    return at


def starts_table(tg, pa):
    """One row per start (team-game) with actual BF, pitches, strikeouts and as-of features."""
    app = pa.groupby(["gid", "pitcher"], sort=False).agg(bf=("cls", "size"), np=("nump", "sum"),
                                                          k=("cls", lambda x: int((x == 1).sum())),
                                                          team=("pitteam", "first"), day=("day", "first"),
                                                          sp=("is_sp", "max")).reset_index()
    by_gid = {k: d for k, d in app.groupby("gid", sort=False)}
    hist = defaultdict(lambda: deque(maxlen=60))  # pitcher -> (day, bf, pitches, started)
    pen = defaultdict(lambda: deque(maxlen=40))  # team -> (day, relief bf)
    hook = defaultdict(lambda: deque(maxlen=15))  # team -> starter bf
    league = deque(maxlen=1500)
    rows = []
    for _, block in tg.groupby("date", sort=True):
        lg = float(np.mean(league)) if len(league) > 100 else 23.5
        for r in block.itertuples():
            h = list(hist[r.own_sp])[::-1]
            st = [x for x in h if x[3]]
            a = by_gid[r.gid]
            me = a[a.pitcher == r.own_sp]
            if me.empty:
                continue
            row = {"gid": r.gid, "team": r.team, "opp": r.opp, "pitcher": r.own_sp, "date": r.date, "day": r.day,
                   "season": r.season, "home": r.home, "site": r.site, "game2": int(r.number == 2),
                   "bf": int(me.bf.iloc[0]), "k": int(me.k.iloc[0]), "lg_bf": lg}
            for name, seq in (("s", st), ("a", h)):
                for hl in HL:
                    w = 0.5 ** (np.arange(len(seq)) / hl)
                    row[f"{name}sum{hl}"] = float(np.dot(w, [x[1] for x in seq])) if seq else 0.0
                    row[f"{name}w{hl}"] = float(w.sum())
            row.update(last_st_bf=st[0][1] if st else np.nan, last_bf=h[0][1] if h else np.nan,
                       last_np=h[0][2] if h else np.nan, rest=min(r.day - h[0][0], 400) if h else 400,
                       n_starts=len(st), start_share=np.mean([x[3] for x in h[:6]]) if h else np.nan,
                       season_apps=sum(x[0] > r.day - 100 for x in h),
                       pen3=sum(bf for d, bf in pen[r.team] if r.day - d <= 3),
                       hook=float(np.mean(hook[r.team])) if hook[r.team] else lg, month=r.date.month)
            rows.append(row)
        for r in block.itertuples():
            a = by_gid[r.gid]
            for q in a[a.team == r.team].itertuples():
                started = int(q.pitcher == r.own_sp)
                hist[q.pitcher].append((r.day, q.bf, q.np, started))
                if started:
                    hook[r.team].append(q.bf)
                    league.append(q.bf)
                else:
                    pen[r.team].append((r.day, q.bf))
    return pd.DataFrame(rows)


def _pmf_table(mu, bf, mask):
    """Training-block distribution of BF - round(mu) by bin of mu."""
    offs = np.arange(-MAXBF, MAXBF + 1)
    b = np.digitize(mu, BINS) - 1
    res = bf - np.rint(mu).astype(int)
    allc = np.bincount(np.clip(res[mask], -MAXBF, MAXBF) + MAXBF, minlength=len(offs)).astype(float)
    allc /= allc.sum()
    tab = []
    for i in range(len(BINS) - 1):
        m = mask & (b == i)
        c = np.bincount(np.clip(res[m], -MAXBF, MAXBF) + MAXBF, minlength=len(offs)).astype(float)
        tab.append((c + 20 * allc) / (c.sum() + 20))
    return np.array(tab)


def pmf_from_mu(mu, bf, train):
    """(n x MAXBF+1) pmf of batters faced, support 1..MAXBF."""
    tab = _pmf_table(mu, bf, train)
    b = np.digitize(mu, BINS) - 1
    m = np.rint(mu).astype(int)
    out = np.zeros((len(mu), MAXBF + 1))
    k = np.arange(MAXBF + 1)
    for i in range(len(mu)):
        out[i] = tab[b[i]][np.clip(k - m[i], -MAXBF, MAXBF) + MAXBF]
    out[:, 0] = 0
    return out / out.sum(1, keepdims=True)


def crps(pmf, y):
    cdf = np.cumsum(pmf, 1)
    return float(np.mean(((cdf - (np.arange(pmf.shape[1])[None, :] >= y[:, None])) ** 2).sum(1)))


def fit(st, opp_rates):
    """Adds mu_ewma / mu_ml and returns (pmf_ewma, pmf_ml, params)."""
    split = D.split_of(st.season)
    tr, va = split == "train", split == "val"
    bf = st.bf.to_numpy()
    y = np.minimum(bf, MAXBF)

    def ewma(hl, n0, a):
        lg = st.lg_bf
        s = (st[f"ssum{hl}"] + n0 * lg) / (st[f"sw{hl}"] + n0)
        al = (st[f"asum{hl}"] + n0 * lg) / (st[f"aw{hl}"] + n0)
        return (a * s + (1 - a) * al).to_numpy()

    best = None
    for hl in HL:
        for n0 in N0:
            for a in (0.0, 0.25, 0.5, 0.75, 1.0):
                mu = ewma(hl, n0, a)
                score = crps(pmf_from_mu(mu, y, tr)[va], y[va])
                if best is None or score < best[0]:
                    best = (score, hl, n0, a)
    _, hl, n0, a = best
    st["mu_ewma"] = ewma(hl, n0, a)
    opp_k, opp_reach = opp_rates(st.opp.to_numpy(object), st.day.to_numpy())
    X = st[["mu_ewma", "lg_bf", "last_st_bf", "last_bf", "last_np", "rest", "n_starts", "start_share", "season_apps",
            "pen3", "hook", "month", "game2", "home"]].copy()
    X["opp_k"], X["opp_reach"] = opp_k, opp_reach
    for h in (2, 16):
        X[f"s{h}"] = st[f"ssum{h}"] / st[f"sw{h}"].replace(0, np.nan)
        X[f"a{h}"] = st[f"asum{h}"] / st[f"aw{h}"].replace(0, np.nan)
    fits = {}
    for depth, it in ((2, 300), (3, 300), (4, 300)):
        m = HistGradientBoostingRegressor(max_depth=depth, max_iter=it, learning_rate=0.03, min_samples_leaf=100,
                                          early_stopping=False, random_state=SEED).fit(X[tr], y[tr])
        mu = np.clip(m.predict(X), 3, 32)
        fits[depth] = (crps(pmf_from_mu(mu, y, tr)[va], y[va]), mu)
    depth = min(fits, key=lambda d: fits[d][0])
    st["mu_ml"] = fits[depth][1]
    params = {"ewma": {"half_life_starts": hl, "prior_starts": n0, "start_weight": a, "val_crps": best[0]},
              "ml": {"max_depth": depth, "val_crps": fits[depth][0]}}
    return pmf_from_mu(st.mu_ewma.to_numpy(), y, tr), pmf_from_mu(st.mu_ml.to_numpy(), y, tr), params
