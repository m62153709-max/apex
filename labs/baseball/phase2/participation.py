"""Who will bat? Candidate set and participation features from previous games only; PA-count distributions.

A candidate for a team-game is a player who started (not as that game's pitcher) in one of the team's previous 15
games and has not since appeared for another team. The actual lineup of the game is never used here, except to
label outcomes (started / lineup slot).
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from apex import SEED
from labs.baseball.common import retro, YEARS, FRANCHISE
from labs.baseball.phase2 import data as D

KPA = 8  # PA counts 0..7 (top bin = 7+)
PFEAT = ["share5", "share10", "share30", "last", "gap", "idle", "hand_share", "hand_n", "slot", "game2", "recent_app",
         "team_hand_known"]


def team_games(g):
    cols = ["gid", "id", "team", "p_gs", "gametype", "stattype"]
    p = pd.concat([retro(y, "pitching", cols) for y in YEARS], ignore_index=True)
    p = p[(p.gametype == "regular") & (p.stattype == "value") & (p.p_gs == 1)].copy()
    p["team"] = p.team.replace(FRANCHISE)
    sp = p.set_index(["gid", "team"]).id.to_dict()
    rows = []
    for r in g.itertuples():
        for team, opp, home in ((r.hometeam, r.visteam, 1), (r.visteam, r.hometeam, 0)):
            rows.append((r.gid, r.date, r.day, r.season, r.number, r.site, team, opp, home, sp.get((r.gid, team)),
                         sp.get((r.gid, opp))))
    t = pd.DataFrame(rows, columns=["gid", "date", "day", "season", "number", "site", "team", "opp", "home", "own_sp",
                                    "opp_sp"])
    return t.dropna(subset=["own_sp", "opp_sp"]).sort_values(["date", "number", "gid", "home"]).reset_index(drop=True)


def candidates(tg, bat, hand):
    """One row per (team-game, candidate) with participation features and the outcome."""
    lines = {k: d for k, d in bat.groupby(["gid", "team"])}
    hist = defaultdict(lambda: deque(maxlen=40))   # team -> (day, opp hand, {player: slot}, appeared)
    last_team, last_app = {}, {}
    rows = []
    for _, block in tg.groupby("date", sort=True):
        for r in block.itertuples():
            h = hist[r.team]
            if not h:
                continue
            ohand = hand.get(r.opp_sp, "R")
            games = list(h)[::-1]  # most recent first
            cands = {}
            for gm in games[:15]:
                for pid, s in gm[2].items():
                    cands.setdefault(pid, True)
            line = lines.get((r.gid, r.team))
            act = {} if line is None else {x.id: x for x in line.itertuples()}
            same = [gm for gm in games if gm[1] == ohand][:20]
            for pid in cands:
                if last_team.get(pid) != r.team:
                    continue
                st = [pid in gm[2] for gm in games]
                slots = [gm[2][pid] for gm in games if pid in gm[2]][:10]
                gap = next(i for i, v in enumerate(st) if v)
                idle = next((i for i, gm in enumerate(games) if pid in gm[3]), len(games))
                wt = 0.8 ** np.arange(len(slots))
                a = act.get(pid)
                started = int(a is not None and a.b_seq == 1 and a.b_lp >= 1)
                rows.append((r.gid, r.team, pid, np.mean(st[:5]), np.mean(st[:10]), np.mean(st[:30]), float(st[0]),
                             min(r.day - last_app.get(pid, r.day - 200), 200), idle,
                             (sum(pid in gm[2] for gm in same) + 2 * np.mean(st[:30])) / (len(same) + 2), len(same),
                             float(np.dot(wt, slots) / wt.sum()), int(r.number == 2),
                             np.mean([pid in gm[3] for gm in games[:10]]), len(games), started))
        for r in block.itertuples():
            line = lines.get((r.gid, r.team))
            if line is None:
                continue
            starters, appeared = {}, set()
            for x in line.itertuples():
                if x.b_pa > 0 or x.b_seq == 1:
                    appeared.add(x.id)
                if x.b_seq == 1 and x.b_lp >= 1 and x.id != r.own_sp:
                    starters[x.id] = x.b_lp
            hist[r.team].append((r.day, hand.get(r.opp_sp, "R"), starters, appeared))
            for pid in appeared:
                last_team[pid], last_app[pid] = r.team, r.day
    c = pd.DataFrame(rows, columns=["gid", "team", "id"] + PFEAT + ["started"])
    return c


def fit_start(c, split):
    """P(start): tune logistic against boosting on validation log loss."""
    tr, va = split == "train", split == "val"
    X, y = c[PFEAT].to_numpy(float), c.started.to_numpy()
    fits = {}
    for C_ in (0.1, 1.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=3000)).fit(X[tr], y[tr])
        fits[f"logit_C{C_}"] = m.predict_proba(X)[:, 1]
    for depth, it in ((3, 200), (5, 300)):
        m = HistGradientBoostingClassifier(max_depth=depth, max_iter=it, learning_rate=0.05, min_samples_leaf=200,
                                           early_stopping=False, random_state=SEED).fit(X[tr], y[tr])
        fits[f"gbm_d{depth}"] = m.predict_proba(X)[:, 1]

    def ll(p):
        p = np.clip(p[va], 1e-5, 1 - 1e-5)
        return -np.mean(y[va] * np.log(p) + (1 - y[va]) * np.log1p(-p))

    scores = {k: ll(p) for k, p in fits.items()}
    best = min(scores, key=scores.get)
    return fits[best], best, scores


def fit_pa_count(slot, home, off, opp_ra, n_pa, mask):
    """P(PA = 0..7 | starts) from lineup slot, home, team offence and opposing starter."""
    X = np.column_stack([slot, np.square(slot), home, home * slot, off, opp_ra]).astype(float)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    m.fit(X[mask], np.minimum(n_pa[mask], KPA - 1))

    def predict(slot, home, off, opp_ra):
        X = np.column_stack([slot, np.square(slot), home, home * slot, off, opp_ra]).astype(float)
        out = np.zeros((len(X), KPA))
        out[:, m[-1].classes_] = m.predict_proba(X)
        return out

    return predict


def bench_table(p_start, started, n_pa, mask):
    """P(PA | does not start) by bins of p_start (training block)."""
    edges = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 1.01])
    b = np.digitize(p_start, edges) - 1
    tab = np.zeros((len(edges) - 1, KPA))
    for i in range(len(edges) - 1):
        m = mask & (started == 0) & (b == i)
        tab[i] = np.bincount(np.minimum(n_pa[m], KPA - 1), minlength=KPA) + 0.5
    tab /= tab.sum(1, keepdims=True)
    return lambda p: tab[np.digitize(p, edges) - 1]
